# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exclusive leases of this host's GPUs, shared by the Docker and native executors.

Requests are served first in, first out. A card is leased under its cross-process ``flock``
(:mod:`kda.gpu_locks`), so every broker and judge of the host agrees on who holds it, and only
while no foreign compute process runs on it. Without an explicit list the pool is what this
process may use itself: its ``CUDA_VISIBLE_DEVICES`` or Slurm allocation. A lease returns its cards once the job is gone and
its SM clocks are reset (:mod:`kda.gpu_clocks`); a card that cannot be returned clean stays
locked until the executor is closed.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import subprocess
import sys
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .. import gpu_clocks, gpu_locks
from .executor import (
    DEFAULT_EXEC_HOOKS,
    AttemptOutcome,
    BackendKind,
    ExecHooks,
    ExecProvenance,
    ExecRequest,
    ExecResult,
    ExecutorCapacityError,
    LeaseAttempt,
    QueueUpdate,
)

QUERY_TIMEOUT_S = 60


def _gpu_lease():
    # Deferred: kda.judge imports this package.
    from ..judge import gpu_lease

    return gpu_lease


def device_ids(gpus: Iterable[str]) -> list[str]:
    """Leased cards as CUDA and the container toolkit must be told about them."""
    cards = [int(gpu) for gpu in gpus]
    return _gpu_lease().cuda_visible_devices(cards).split(",")


def device_uuids(gpus: Iterable[str]) -> list[str]:
    """Leased cards' UUIDs, by which CDI names them."""
    return _gpu_lease().gpu_uuids([int(gpu) for gpu in gpus])


class _LeaseTimeout(Exception):
    """No clean cards came free within ``lease_timeout_s``."""


@dataclass(eq=False)
class _QueueEntry:
    hooks: ExecHooks
    last_reported: tuple[int, int] | None = None


@dataclass
class Lease:
    """Cards held for one attempt of a request."""

    gpus: tuple[str, ...]
    leased_at: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None
    # Cards whose SM clock is reset when the lease ends.
    locked: list[str] = field(default_factory=list)
    # Ends the job for good before the cards are returned; whether it did.
    end_job: Callable[[], bool] | None = None
    # Why the cards could not be returned, if so.
    problem: str | None = None

    def attempt(
        self, outcome: AttemptOutcome, exit_code: int | None = None
    ) -> LeaseAttempt:
        return LeaseAttempt(
            leased_at=self.leased_at,
            gpus=self.gpus,
            started_at=self.started_at,
            ended_at=self.ended_at or time.time(),
            outcome=outcome,
            exit_code=exit_code,
        )


class LocalGpuExecutor:
    """The part of a :class:`~kda.backends.executor.GpuExecutor` that leases local cards."""

    backend: BackendKind

    def __init__(
        self,
        *,
        gpus: Iterable[str] | None = None,
        gpu_indices: Iterable[int | str] | None = None,
        cuda_python: Path | None = None,
        lock_dir: Path | None = None,
        recheck_interval: float = 1.0,
    ) -> None:
        if gpus is not None and gpu_indices is not None:
            raise ValueError("use either gpus or gpu_indices, not both")
        if gpu_indices is not None:
            gpus = map(str, gpu_locks.normalize_gpu_indices(gpu_indices) or ())
        elif gpus is None:
            gpus = map(str, _gpu_lease().visible_gpu_indices(cuda_python=cuda_python))
        self._pool = list(dict.fromkeys(gpus))
        self._free = list(self._pool)
        self._lock_dir = Path(lock_dir or gpu_locks.DEFAULT_LOCK_DIR)
        self._card_locks: dict[str, int] = {}
        self._recheck_interval = recheck_interval
        self._waiting: deque[_QueueEntry] = deque()
        self._active_leases = 0
        self._wakeups: set[asyncio.Future[None]] = set()
        self._running: set[asyncio.Future[ExecResult]] = set()
        self._returning: set[asyncio.Future[None]] = set()
        self._closed = False
        self._threads = ThreadPoolExecutor(
            max_workers=2 * len(self._pool) + 4,
            thread_name_prefix=f"kda-{self.backend}",
        )

    @property
    def capacity(self) -> int:
        return len(self._pool)

    @staticmethod
    def _query_gpu_smi(gpu: str) -> tuple[str, str]:
        """``(model, driver version)`` of one card, ``"unknown"`` where nvidia-smi is silent."""
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    gpu,
                    "--query-gpu=name,driver_version",
                    "--format=csv,noheader",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=QUERY_TIMEOUT_S,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        model, _, driver = out.partition("\n")[0].partition(",")
        return model.strip() or "unknown", driver.strip() or "unknown"

    def _runtime_digest(self) -> str | None:
        raise NotImplementedError

    def runtime_identity(self) -> str | None:
        """What a cache warmed by this executor is valid for: its runtime, GPU model and driver.

        ``None`` when they cannot be determined, or differ between the cards of the pool.
        """
        digest = self._runtime_digest()
        gpus = {self._query_gpu_smi(gpu) for gpu in self._pool}
        if digest is None or len(gpus) != 1 or "unknown" in (gpu := gpus.pop()):
            return None
        return "\0".join((digest, *gpu))

    async def execute(
        self,
        request: ExecRequest,
        hooks: ExecHooks = DEFAULT_EXEC_HOOKS,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> ExecResult:
        """Run ``request``; when this returns or raises, its job is gone."""
        if request.gpus > self.capacity:
            raise ExecutorCapacityError(
                f"requested {request.gpus} GPUs, but the {self.backend} executor pool "
                f"has {self.capacity}"
            )
        mhz = request.lock_clock_mhz
        if mhz is not None and gpu_clocks.valid_mhz(mhz) is None:
            note = f"--lock-clock takes MHz from 1 to {gpu_clocks.MAX_MHZ}"
            hooks.on_status(
                QueueUpdate(backend=self.backend, phase="configuring", note=note)
            )
            return ExecResult(exit_code=2, clock_answered=True, error_note=note)

        attempts: list[LeaseAttempt] = []
        run = asyncio.ensure_future(self._run(request, hooks, attempts))
        self._running.add(run)
        run.add_done_callback(self._running.discard)

        async def cancel_on_event(event: asyncio.Event) -> None:
            await event.wait()
            run.cancel()

        canceller = (
            asyncio.ensure_future(cancel_on_event(cancel_event))
            if cancel_event is not None
            else None
        )
        try:
            return await run
        except _LeaseTimeout as exc:
            return ExecResult(
                exit_code=1,
                lease_timed_out=True,
                attempts=tuple(attempts),
                error_note=str(exc),
            )
        except asyncio.CancelledError:
            if cancel_event is None or not cancel_event.is_set():
                raise
            return ExecResult(exit_code=130, cancelled=True, attempts=tuple(attempts))
        finally:
            if canceller is not None:
                canceller.cancel()

    async def _run(
        self, request: ExecRequest, hooks: ExecHooks, attempts: list[LeaseAttempt]
    ) -> ExecResult:
        raise NotImplementedError

    async def _offload(self, func, *args):
        """Run a blocking call in a thread; a cancelled caller still waits for its end."""
        call = asyncio.get_running_loop().run_in_executor(
            self._threads, functools.partial(func, *args)
        )
        try:
            return await asyncio.shield(call)
        except asyncio.CancelledError:
            await asyncio.wait({call})
            raise

    def _wake_waiting(self) -> None:
        for wakeup in self._wakeups:
            if not wakeup.done():
                wakeup.set_result(None)
        self._wakeups.clear()

    def _notify_queue_positions(self) -> None:
        depth = len(self._waiting) + self._active_leases
        for position, entry in enumerate(self._waiting, 1):
            if entry.last_reported == (position, depth):
                continue
            entry.last_reported = (position, depth)
            update = QueueUpdate(
                backend=self.backend,
                phase="queued",
                position=position,
                queue_depth=depth,
            )
            # Another job's broken hook must not cost this one its lease.
            with contextlib.suppress(Exception):
                entry.hooks.on_status(update)

    def _note_queued(self, entry: _QueueEntry, note: str) -> None:
        entry.hooks.on_status(
            QueueUpdate(
                backend=self.backend,
                phase="queued",
                position=self._waiting.index(entry) + 1,
                queue_depth=len(self._waiting) + self._active_leases,
                note=note,
            )
        )

    async def _acquire(self, count: int, hooks: ExecHooks) -> tuple[str, ...]:
        entry = _QueueEntry(hooks)
        self._waiting.append(entry)
        told: set[str] = set()
        waiting_for = "a free GPU" if count == 1 else f"{count} free GPUs"
        loop = asyncio.get_running_loop()
        try:
            while True:
                wakeup: asyncio.Future[None] = loop.create_future()
                self._wakeups.add(wakeup)
                try:
                    if self._waiting[0] is entry:
                        gpus = await self._take_clean_gpus(count, entry, told)
                        if gpus:
                            self._active_leases += 1
                            return gpus
                    self._notify_queue_positions()
                    if waiting_for not in told:
                        told.add(waiting_for)
                        self._note_queued(entry, f"waiting for {waiting_for}...")
                    await asyncio.wait({wakeup}, timeout=self._recheck_interval)
                finally:
                    self._wakeups.discard(wakeup)
        finally:
            self._waiting.remove(entry)
            self._notify_queue_positions()
            self._wake_waiting()

    async def _take_clean_gpus(
        self, count: int, entry: _QueueEntry, told: set[str]
    ) -> tuple[str, ...] | None:
        if len(self._free) < count:
            return None
        acquired: list[str] = []
        try:
            for gpu in [g for g in self._pool if g in self._free]:
                occupied = await self._offload(gpu_locks.foreign_pids, gpu)
                lock_fd = (
                    None if occupied else gpu_locks.try_lock_card(gpu, self._lock_dir)
                )
                if lock_fd is not None:
                    self._free.remove(gpu)
                    self._card_locks[gpu] = lock_fd
                    acquired.append(gpu)
                    if len(acquired) == count:
                        return tuple(acquired)
                elif gpu not in told:
                    told.add(gpu)
                    reason = (
                        "occupied by a foreign process"
                        if occupied
                        else "held by another GPU job"
                    )
                    self._note_queued(entry, f"GPU {gpu} is {reason}; skipping it")
            return None
        finally:
            if len(acquired) != count:
                self._return_cards(acquired)

    def _return_cards(self, gpus: Iterable[str]) -> None:
        for gpu in gpus:
            gpu_locks.unlock_card(self._card_locks.pop(gpu, None))
            self._free.append(gpu)

    @contextlib.asynccontextmanager
    async def _leased(
        self, request: ExecRequest, hooks: ExecHooks, attempts: list[LeaseAttempt]
    ) -> AsyncIterator[Lease]:
        """Hold the request's cards until its job is gone, even when cancelled.

        The attempt is reported however it ends: one not ended by :meth:`_finish` was
        cancelled or failed.
        """
        try:
            async with asyncio.timeout(request.lease_timeout_s):
                lease = Lease(await self._acquire(request.gpus, hooks))
        except TimeoutError as exc:
            raise _LeaseTimeout(
                f"{request.gpus} clean GPU(s) did not come free within "
                f"{request.lease_timeout_s:g}s; the job was not run"
            ) from exc
        recorded = len(attempts)
        try:
            yield lease
        except asyncio.CancelledError:
            attempts.append(lease.attempt("cancelled"))
            raise
        except Exception:
            attempts.append(lease.attempt("error"))
            raise
        finally:
            returning = asyncio.ensure_future(self._end_lease(lease))
            self._returning.add(returning)
            returning.add_done_callback(self._returning.discard)
            # Once the cards are on their way back: a failing hook cannot keep them.
            if len(attempts) > recorded:
                hooks.on_attempt(attempts[-1])
            try:
                await asyncio.shield(returning)
            except asyncio.CancelledError:
                # The cards are not free until the job is gone, cancelled or not.
                await asyncio.wait({returning})
                raise

    def _finish(
        self,
        request: ExecRequest,
        lease: Lease,
        attempts: list[LeaseAttempt],
        provenance: ExecProvenance,
        outcome: AttemptOutcome,
        exit_code: int,
        note: str | None = None,
    ) -> ExecResult:
        attempts.append(
            lease.attempt(outcome, None if outcome == "foreign" else exit_code)
        )
        return ExecResult(
            exit_code=exit_code,
            timed_out=outcome == "timeout",
            clock_answered=request.lock_clock_mhz is not None,
            provenance=provenance,
            attempts=tuple(attempts),
            error_note=note,
        )

    async def _end_lease(self, lease: Lease) -> None:
        if lease.end_job is not None and not await self._offload(lease.end_job):
            lease.problem = "its container could not be removed"
        for gpu in lease.locked:
            if not await self._offload(gpu_clocks.reset_sm_clock, gpu):
                lease.problem = f"the SM clock of GPU {gpu} could not be reset"
        self._active_leases -= 1
        if lease.problem is None:
            self._return_cards(lease.gpus)
        else:
            cards = ",".join(lease.gpus)
            sys.stderr.write(
                f"kda-{self.backend}: keeping GPU {cards} locked; {lease.problem}\n"
            )
        self._notify_queue_positions()
        self._wake_waiting()

    async def _lock_clocks(
        self, lease: Lease, mhz: int | None, hooks: ExecHooks
    ) -> tuple[tuple[int, str] | None, int | None]:
        """Lock the leased cards' SM clocks: (the exit status and reason why not, or None; the clock applied)."""
        if mhz is None:
            return None, None
        refusal: tuple[int, str] | None = None
        readings: list[int | None] = []
        try:
            for gpu in lease.gpus:
                lease.locked.append(gpu)
                await self._offload(gpu_clocks.lock_sm_clock, gpu, mhz)
                readings.append(await self._offload(gpu_clocks.applied_sm_clock, gpu))
            # The card snaps a request to one of its supported clocks: report what each card reads right after the
            # lock, and export a clock only when every card read the same one.
            agreed = readings[0] if readings and None not in readings and len(set(readings)) == 1 else None
            cards = ",".join(lease.gpus)
            if agreed is None:
                seen = ", ".join(f"GPU {g}: {r if r is not None else 'unknown'}" for g, r in zip(lease.gpus, readings))
                note = (f"SM clock of GPU {cards} locked at a request of {mhz} MHz until the job ends; "
                        f"read back after the lock: {seen}")
            elif agreed != mhz:
                note = (f"SM clock of GPU {cards} locked at {agreed} MHz (requested {mhz}: the card snapped it) "
                        "until the job ends")
            else:
                note = f"SM clock of GPU {cards} locked at {mhz} MHz until the job ends"
        except gpu_clocks.ClockLockDenied as exc:
            lease.locked.pop()
            note = (
                "cannot lock the SM clock: this host does not allow locking "
                f"GPU clocks ({exc}); the job was not run"
            )
            refusal = gpu_clocks.NO_PERMISSION, note
        except gpu_clocks.ClockLockFailed as exc:
            note = (
                f"locking the SM clock at {mhz} MHz failed ({exc}); the job was not run"
            )
            refusal = 1, note
        hooks.on_status(
            QueueUpdate(
                backend=self.backend,
                phase="configuring",
                gpus=lease.gpus,
                locked_clock_mhz=None if refusal else agreed,
                note=note,
            )
        )
        return refusal, (None if refusal else agreed)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        for run in self._running:
            run.cancel()
        await asyncio.gather(*self._running, return_exceptions=True)
        await asyncio.gather(*self._returning, return_exceptions=True)
        for lock_fd in self._card_locks.values():
            gpu_locks.unlock_card(lock_fd)
        self._card_locks.clear()
        self._threads.shutdown(wait=False, cancel_futures=True)
