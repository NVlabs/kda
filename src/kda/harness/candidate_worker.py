# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated process for executing an untrusted candidate kernel."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import shutil
import signal
import statistics
import sys
import tempfile
import time
import traceback
from functools import partial
from pathlib import Path

import torch
import torch.multiprocessing as torch_multiprocessing

from kda.harness import fence
from kda.harness.graph_rebind import rebind

_CUPTI_ESTIMATION_CALLS = 6
# As bench_common._keep_card_busy: a few warmup calls of a launch-bound kernel
# do not take the card out of its idle state, so every timing first keeps it
# busy with the timed call for at least this long.
WARMUP_MIN_S = 0.1


def keep_card_busy(invoke, sync, seconds, clock, sleep) -> None:
    """Run ``invoke`` for at least ``seconds``, idling after every call for as
    long as it took, up to the deadline: back to back, a compute-bound kernel
    would push the card into its power cap instead."""
    deadline = clock() + seconds
    while (began := clock()) < deadline:
        invoke()
        sync()
        now = clock()
        idle = now - began
        if now + idle > deadline:
            idle = deadline - now
        if idle > 0:
            sleep(idle)


class CandidateWorkerError(RuntimeError):
    """The isolated candidate process failed or violated the RPC protocol."""


def _set_child_subreaper() -> None:
    """Make the conductor adopt orphaned descendants of isolated worker processes."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
    except (AttributeError, OSError) as exc:
        raise CandidateWorkerError("cannot enable PR_SET_CHILD_SUBREAPER") from exc
    if result != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, "cannot enable PR_SET_CHILD_SUBREAPER")


def _process_tree(root_pid: int) -> tuple[frozenset[int], frozenset[int]]:
    """Return ``(live_descendants, direct_zombie_children)`` of ``root_pid``."""
    try:
        proc_dirs = [path for path in Path("/proc").iterdir() if path.name.isdigit()]
    except OSError as exc:
        raise CandidateWorkerError("cannot inspect candidate child processes") from exc
    children: dict[int, list[int]] = {}
    zombies: set[int] = set()
    direct_zombies: set[int] = set()
    for proc_dir in proc_dirs:
        try:
            status = (proc_dir / "status").read_text()
        except OSError:
            # The process exited between listing /proc and reading its status.
            continue
        pid = int(proc_dir.name)
        ppid: int | None = None
        is_zombie = False
        threads = 1
        for line in status.splitlines():
            if line.startswith("State:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "Z":
                    is_zombie = True
            elif line.startswith("PPid:"):
                ppid = int(line.split()[1])
            elif line.startswith("Threads:"):
                threads = int(line.split()[1])
        # An exited thread-group leader whose sibling threads are still running
        # reports State: Z with Threads > 1; treat it as live, not a dead zombie.
        if is_zombie and threads <= 1:
            zombies.add(pid)
            if ppid == root_pid:
                direct_zombies.add(pid)
        if ppid is not None:
            children.setdefault(ppid, []).append(pid)
    descendants: set[int] = set()
    frontier = [root_pid]
    while frontier:
        for child in children.get(frontier.pop(), ()):
            if child not in descendants:
                descendants.add(child)
                frontier.append(child)
    return frozenset(descendants - zombies), frozenset(direct_zombies)


def _descendant_process_ids(root_pid: int) -> frozenset[int]:
    """Return live (non-zombie) descendant PIDs of ``root_pid``."""
    live, _ = _process_tree(root_pid)
    return live


# Startup PIDs owned by live CandidateWorker instances in this conductor (e.g. a
# separate baseline worker), so one worker never mistakes another for an orphan.
_ACTIVE_WORKER_PIDS: dict[int, frozenset[int]] = {}


def _load_module(path: Path, module_name: str):
    sys.path.insert(0, str(path.resolve().parent))
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _candidate_run(module):
    if hasattr(module, "prepare") or hasattr(module, "prepare_benchmark"):
        raise TypeError(
            "KDA accepts run(*inputs) only. Remove prepare and put per-call work in run."
        )
    run = getattr(module, "run", None)
    if not callable(run):
        raise TypeError("candidate module must expose run(*inputs)")
    return run


def _isolate_editable_tvm_ffi() -> None:
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if finder.__class__.__module__ != "_apache_tvm_ffi_editable"
    ]
    for name in list(sys.modules):
        if name == "tvm_ffi" or name.startswith("tvm_ffi."):
            del sys.modules[name]


def _materialized_outputs(
    result,
    device: torch.device,
    tensor_type=torch.Tensor,
    strided_layout=torch.strided,
) -> tuple[str, list]:
    if type(result) is tensor_type:
        kind = "tensor"
        outputs = [result]
    elif isinstance(result, tuple):
        kind = "tuple"
        outputs = list(result)
    elif isinstance(result, list):
        kind = "list"
        outputs = result
    else:
        raise TypeError("candidate output must be a tensor, tuple, or list")

    for output in outputs:
        if output is None and kind != "tensor":
            # an optional output the definition declares absent for this workload
            continue
        if type(output) is not tensor_type:
            raise TypeError("every candidate output must be a tensor")
        if output.device != device:
            raise TypeError(
                f"candidate output is on {output.device}, expected {device}"
            )
        if output.layout != strided_layout:
            raise TypeError("candidate output must be a strided tensor")
    return kind, outputs


def _write_outputs(
    result,
    device: torch.device,
    path: Path,
    *,
    save_file,
    materialize=_materialized_outputs,
) -> dict:
    kind, outputs = materialize(result, device)
    strided = [
        index
        for index, output in enumerate(outputs)
        if output is not None and not output.is_contiguous()
    ]
    tensors = {
        f"output_{index}": output.detach().to(device="cpu", copy=True).contiguous()
        for index, output in enumerate(outputs)
        if output is not None
    }
    path.unlink(missing_ok=True)
    save_file(tensors, str(path))
    none = [index for index, output in enumerate(outputs) if output is None]
    return {"kind": kind, "count": len(outputs), "none": none, "strided": strided}


def _storage_pointers(outputs) -> set[int]:
    """Where the outputs' storage starts. An empty output has none (its data_ptr is 0 on
    every call), so it is never taken for storage reused across calls. A view counts by
    the storage it views, so an offset into a kept buffer is still reuse."""
    return {output.untyped_storage().data_ptr() for output in outputs if output.numel()}


def _copy_into(captured, fresh):
    if captured.shape != fresh.shape:
        raise RuntimeError("graph rebind shape mismatch")
    return captured.copy_(fresh)


def _rebind_graph_args(
    captured_args,
    fresh_args,
    refresh,
    *,
    _rebind=rebind,
    _take=_copy_into,
    _tensor_type=torch.Tensor,
) -> None:
    """Copy fresh contents into the buffers a captured graph reads, the ones
    :func:`kda.harness.graph_rebind.rebind` names. What it calls is bound here, before
    candidate code is imported, so rebinding these module names cannot reach a rebind."""
    _rebind(captured_args, fresh_args, refresh, _take, _tensor_type)


class _TrustedTimer:
    """Capture the CUPTI entrypoint before importing candidate-controlled code."""

    def __init__(self, device: torch.device) -> None:
        try:
            importlib.import_module("cupti.cupti")
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "CUPTI Python bindings are unavailable; timer fallback is forbidden"
            ) from exc
        try:
            version = importlib.metadata.version("cupti-python")
            major = int(version.split(".", 1)[0])
        except (importlib.metadata.PackageNotFoundError, ValueError) as exc:
            raise RuntimeError("cannot verify the cupti-python version") from exc
        if major < 13:
            raise RuntimeError(
                f"cupti-python {version} is too old; CUPTI 13+ is required"
            )

        testing = importlib.import_module("flashinfer.testing")
        self._testing = testing
        self._bench = testing.bench_gpu_time_with_cupti
        self._fallback_timers = {
            name: getattr(testing, name)
            for name in (
                "bench_gpu_time_with_cuda_event",
                "bench_gpu_time_with_cudagraph",
            )
            if hasattr(testing, name)
        }
        self._setattr = setattr
        self._sync = torch.cuda.synchronize
        # Captured with its settings before candidate import, like the timer itself.
        self._keep_card_busy = keep_card_busy
        self._warmup_min_s = WARMUP_MIN_S
        self._clock = time.perf_counter
        self._sleep = time.sleep
        self._float = float
        self._isfinite = math.isfinite
        self._device = device
        try:
            self._reset_persisting_l2 = (
                torch.cuda.cudart().cudaCtxResetPersistingL2Cache
            )
        except (AttributeError, RuntimeError):
            self._reset_persisting_l2 = None

    def reset_persisting_l2(self) -> None:
        if self._reset_persisting_l2 is None:
            return
        result = self._reset_persisting_l2()
        if isinstance(result, int) and result != 0:
            raise RuntimeError(f"cudaCtxResetPersistingL2Cache failed with {result}")

    def measure(
        self,
        invoke,
        *,
        warmup: int,
        iters: int,
        use_cuda_graph: bool = False,
        keep_busy: bool = False,
    ):
        def reject_fallback(*_args, **_kwargs):
            raise RuntimeError("FlashInfer attempted a non-CUPTI timer fallback")

        self.reset_persisting_l2()
        # Only scoring replays may run extra calls: a per-call timing batch counts them.
        if keep_busy:
            self._keep_card_busy(
                invoke, self._sync, self._warmup_min_s, self._clock, self._sleep
            )
        try:
            for name in self._fallback_timers:
                self._setattr(self._testing, name, reject_fallback)
            values = self._bench(
                fn=invoke,
                dry_run_iters=warmup,
                repeat_iters=iters,
                input_args=(),
                cold_l2_cache=True,
                use_cuda_graph=use_cuda_graph,
            )
        finally:
            for name, timer in self._fallback_timers.items():
                self._setattr(self._testing, name, timer)
        self._sync(self._device)
        times = [self._float(value) for value in values]
        if not times or any(not self._isfinite(value) or value <= 0 for value in times):
            raise RuntimeError(f"CUPTI returned invalid timings: {times!r}")
        return times

    def synchronize(self) -> None:
        self._sync(self._device)


def _send_response(
    send_bytes, request_id: int, *, _dumps=json.dumps, **payload
) -> None:
    response = {"request_id": request_id, **payload}
    send_bytes(_dumps(response, sort_keys=True, separators=(",", ":")).encode())


# What any interpreter, CUDA and the toolchains read; /opt less what a dedicated cell's judge keeps
# there (the task, with its holdouts).
_SYSTEM = tuple(
    Path(one)
    for one in (
        "/usr",
        "/lib",
        "/lib32",
        "/lib64",
        "/bin",
        "/sbin",
        "/etc",
        "/opt",
        "/sys",
    )
)
_JUDGE_ONLY = (Path("/opt/kda-source/task"),)


def _editable_roots() -> set[str]:
    """The package directories of the interpreter's setuptools editable installs, such as
    an image's SGLang: the import hook their ``.pth`` installs finds them, not ``sys.path``."""
    return {
        str(path)
        for name, module in list(sys.modules.items())
        if name.startswith("__editable___") and name.endswith("_finder")
        for path in getattr(module, "MAPPING", {}).values()
    }


def _confine(candidate: Path, scratch: Path) -> None:
    """Fence this worker before CUDA starts a thread and before any candidate code runs.

    It reads the system, its interpreter, the harness and the candidate's own files (the top
    directory holding the candidate under the cwd, the submission in an evaluation), and writes
    files only in its scratch directory, which is its home and temporary directory from now on,
    /dev and /proc: not the task (holdouts, hidden workloads), the datasets (its inputs come
    from the conductor), the judge's or the cell's other files, or the caches the baseline is
    timed from.
    """
    home, tmp = scratch / "home", scratch / "tmp"
    home.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    os.environ.update(
        HOME=str(home), TMPDIR=str(tmp), XDG_CACHE_HOME=str(home / ".cache")
    )
    tempfile.tempdir = None
    # Landlock confines the calling thread and those it starts, not one already running.
    threads = os.listdir("/proc/self/task")
    if len(threads) != 1:
        names = sorted(
            Path(f"/proc/self/task/{one}/comm").read_text().strip() for one in threads
        )
        raise CandidateWorkerError(f"threads run before the worker's fence: {names}")
    cwd = Path.cwd()
    if not candidate.is_relative_to(cwd):
        top = candidate.parent
    elif len(parts := candidate.relative_to(cwd).parts) == 1:
        top = cwd
    else:
        top = cwd / parts[0]
    harness_root = Path(__file__).resolve().parents[2]
    hidden = (harness_root / "task", harness_root / "datasets", *_JUDGE_ONLY)
    # What the imports so far listed of a hidden directory stays in the importers' caches.
    sys.path[:] = [
        one
        for one in sys.path
        if not any(Path(one).resolve().is_relative_to(dir) for dir in hidden)
    ]
    sys.path_importer_cache.clear()
    # Spawning puts the conductor's cwd on sys.path for a "" entry: the cwd (the evaluation's
    # workspace, with the conductor's results and caches) is never the interpreter's.
    editable = {
        one
        for one in _editable_roots()
        if not any(Path(one).resolve().is_relative_to(dir) for dir in hidden)
    }
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, *sys.path, *editable}
    python = {
        path
        for path in map(Path, roots)
        if str(path) and not cwd.is_relative_to(path.resolve())
    }
    fence.confine(
        read=(*_SYSTEM, *python, top),
        write=(scratch, Path("/dev"), Path("/proc")),
        hidden=hidden,
    )


def _worker_main(
    connection,
    candidate_path: str,
    module_name: str,
    device_text: str,
    scratch_text: str,
    trusted: bool,
) -> None:
    import safetensors.torch as st

    device = torch.device(device_text)
    run = None
    timer = None
    no_grad = torch.no_grad
    save_file = st.save_file
    receive = connection.recv
    send_response = partial(_send_response, connection.send_bytes)
    timer_measure = None
    timer_reset_persisting_l2 = None
    timer_synchronize = None
    write_outputs = _write_outputs
    materialize_outputs = _materialized_outputs
    storage_pointers = _storage_pointers
    rebind_graph_args = _rebind_graph_args
    monotonic_ns = time.monotonic_ns
    try:
        if not trusted:
            _confine(Path(candidate_path), Path(scratch_text))
        if device.type == "cuda":
            torch.cuda.set_device(device)
            timer = _TrustedTimer(device)
            timer_measure = timer.measure
            timer_reset_persisting_l2 = timer.reset_persisting_l2
            timer_synchronize = timer.synchronize
        send_response(0, status="ready")
    except BaseException as exc:  # noqa: BLE001 - candidate may raise SystemExit.
        send_response(
            0,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )
        return

    while True:
        try:
            request = receive()
        except EOFError:
            return
        request_id = int(request.get("request_id", -1))
        op = request.get("op")
        try:
            if op == "close":
                send_response(request_id, status="ok")
                return
            if run is None:
                _isolate_editable_tvm_ffi()
                run = _candidate_run(_load_module(Path(candidate_path), module_name))
            if op == "call":
                with no_grad():
                    result = run(*request["args"])
                if timer is not None:
                    timer_synchronize()
                output_path = Path(scratch_text) / f"output-{request_id}.safetensors"
                metadata = write_outputs(
                    result, device, output_path, save_file=save_file
                )
                send_response(
                    request_id,
                    status="ok",
                    output=metadata,
                )
                continue
            if op == "time_graph":
                # Eager timing uses time_batch with new inputs for every call.
                if timer is None:
                    raise RuntimeError("isolated timing requires CUDA")
                warmup = int(request["warmup"])
                iters = int(request["iters"])
                if warmup < 0 or iters <= 0:
                    raise ValueError("invalid timing batch")
                run_args = request["args"]

                def invoke(fn=run, args=run_args):
                    with no_grad():
                        return fn(*args)

                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        invoke()
                torch.cuda.current_stream().wait_stream(side)
                timer_synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = invoke()
                times = timer_measure(
                    graph.replay,
                    warmup=warmup,
                    iters=iters,
                    keep_busy=request["keep_busy"],
                )
                timer_synchronize()

                send_response(request_id, status="need_rebind")
                rebind = receive()
                if rebind.get("request_id") != request_id:
                    raise RuntimeError("rebind response mismatch")
                rebind_graph_args(
                    run_args, rebind["args"], set(rebind.get("refresh", ()))
                )
                graph.replay()
                timer_synchronize()

                output_path = Path(scratch_text) / f"output-{request_id}.safetensors"
                metadata = write_outputs(
                    output, device, output_path, save_file=save_file
                )
                send_response(
                    request_id,
                    status="timed_graph",
                    measured_ms=times,
                    output=metadata,
                )
                continue
            if op == "time_batch":
                if timer is None:
                    raise RuntimeError("isolated timing requires CUDA")
                warmup = int(request["warmup"])
                iters = int(request["iters"])
                if warmup < 0 or iters <= 0:
                    raise ValueError("invalid isolated timing batch")
                call_index = 0
                batch_results = []
                held_outputs = []
                seen_output_ptrs = set()

                def invoke_batch(
                    batch_warmup=warmup,
                    batch_iters=iters,
                    batch_request_id=request_id,
                    candidate_run=run,
                    batch_held_outputs=held_outputs,
                    batch_seen_output_ptrs=seen_output_ptrs,
                ):
                    nonlocal call_index
                    timer_reset_persisting_l2()
                    timed_index = call_index - _CUPTI_ESTIMATION_CALLS - batch_warmup
                    if not 0 <= timed_index < batch_iters:
                        timed_index = None
                    send_response(
                        batch_request_id,
                        status="need_input",
                        call_index=call_index,
                        timed_index=timed_index,
                    )
                    supplied = receive()
                    if (
                        supplied.get("request_id") != batch_request_id
                        or supplied.get("call_index") != call_index
                    ):
                        raise RuntimeError("timed input response mismatch")
                    call_args = supplied["args"]
                    call_started_ns = monotonic_ns()
                    with no_grad():
                        result = candidate_run(*call_args)
                    timer_synchronize()
                    call_wall_ms = (monotonic_ns() - call_started_ns) / 1_000_000.0
                    _, outputs = materialize_outputs(result, device)
                    outputs = [output for output in outputs if output is not None]
                    pointers = storage_pointers(outputs)
                    if pointers & batch_seen_output_ptrs:
                        raise RuntimeError(
                            "SEMANTIC ERROR — candidate reused output storage "
                            "across timed calls"
                        )
                    batch_seen_output_ptrs.update(pointers)
                    batch_held_outputs.extend(outputs)
                    send_response(
                        batch_request_id,
                        status="iteration_complete",
                        call_index=call_index,
                        timed_index=timed_index,
                        call_wall_ms=call_wall_ms,
                    )
                    if timed_index is not None:
                        batch_results.append(result)
                    call_index += 1
                    return result

                times = timer_measure(
                    invoke_batch,
                    warmup=warmup,
                    iters=iters,
                )
                expected_calls = _CUPTI_ESTIMATION_CALLS + warmup + iters
                if call_index != expected_calls or len(times) != iters:
                    raise RuntimeError(
                        "unexpected CUPTI call sequence: "
                        f"{call_index}/{expected_calls} calls, {len(times)}/{iters} times"
                    )
                send_response(
                    request_id,
                    status="timed_batch",
                    measured_ms=times,
                    call_count=call_index,
                )
                collect = receive()
                if collect.get("request_id") != request_id:
                    raise RuntimeError("timed output collection mismatch")
                # The worker sees the selected index only after all calls finish.
                selected = collect.get("index")
                if selected is not None:
                    if not 0 <= selected < len(batch_results):
                        raise RuntimeError("invalid timed output index")
                    output_path = (
                        Path(scratch_text) / f"output-{request_id}.safetensors"
                    )
                    metadata = write_outputs(
                        batch_results[selected],
                        device,
                        output_path,
                        save_file=save_file,
                    )
                    send_response(
                        request_id,
                        status="ok",
                        output=metadata,
                    )
                else:
                    send_response(request_id, status="ok")
                continue
            raise RuntimeError(f"unsupported candidate worker operation {op!r}")
        except BaseException as exc:  # noqa: BLE001 - isolate all candidate exits.
            send_response(
                request_id,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                traceback="".join(traceback.format_exception(exc))[-4000:],
            )


class CandidateWorker:
    """Callable proxy whose candidate code lives only in a spawned process."""

    isolated_candidate = True

    def __init__(
        self,
        path: Path,
        module_name: str,
        device: torch.device,
        *,
        trusted: bool = False,
        output_contract=None,
    ) -> None:
        """``trusted``: KDA's own code (a trace task's baseline), run unfenced in the harness's
        home, with its caches; anything else is fenced (:func:`_confine`).
        ``output_contract``: an :class:`~kda.harness.output_contract.OutputContract` every
        call's outputs must keep, the holdout's included."""
        self.path = Path(path).resolve()
        self.module_name = module_name
        self.device = torch.device(device)
        self._trusted = trusted
        self._output_contract = output_contract
        self._process = None
        self._allowed_pids: frozenset[int] = frozenset()
        self._conductor_allowed_pids: frozenset[int] | None = None
        self._known_zombies: frozenset[int] = frozenset()
        _set_child_subreaper()
        self._start()
        atexit.register(self.close)

    def _start(self) -> None:
        self._scratch = Path(tempfile.mkdtemp(prefix="kda-candidate-"))
        context = torch_multiprocessing.get_context("spawn")
        self._connection, child_connection = context.Pipe(duplex=True)
        self._process = context.Process(
            target=_worker_main,
            args=(
                child_connection,
                str(self.path),
                self.module_name,
                str(self.device),
                str(self._scratch),
                self._trusted,
            ),
            daemon=True,
        )
        self._request_id = 0
        # The worker must be one thread when it fences itself. OpenBLAS starts a thread per
        # core when numpy loads (in the worker, with torch, before _worker_main). Spawning
        # also re-runs the conductor's __main__ in the worker, whose imports may start CUDA
        # (flashinfer does), unless __main__ has neither a module spec nor a file: the
        # worker needs nothing of it.
        main = sys.modules["__main__"]
        saved = {
            k: main.__dict__[k] for k in ("__spec__", "__file__") if k in vars(main)
        }
        blas = os.environ.get("OPENBLAS_NUM_THREADS")
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        main.__spec__ = None
        main.__dict__.pop("__file__", None)
        try:
            self._process.start()
        finally:
            main.__dict__.update(saved)
            if blas is None:
                del os.environ["OPENBLAS_NUM_THREADS"]
            else:
                os.environ["OPENBLAS_NUM_THREADS"] = blas
        child_connection.close()
        try:
            response = self._receive(0, timeout_s=300.0)
        except BaseException:
            self.close()
            raise
        if response.get("status") != "ready":
            self.close()
            raise CandidateWorkerError(
                response.get("error", "candidate worker failed to start")
            )
        self._allowed_pids = _descendant_process_ids(self._process.pid)
        own_tree = frozenset({self._process.pid}) | self._allowed_pids
        _ACTIVE_WORKER_PIDS[id(self)] = own_tree
        if self._conductor_allowed_pids is None:
            # Snapshot conductor descendants (e.g. multiprocessing resource_tracker)
            # once after startup, before any candidate code has ever executed.
            self._conductor_allowed_pids = (
                _descendant_process_ids(os.getpid()) - own_tree
            )

    def respawn(self) -> None:
        """Start a fresh isolated worker process (e.g. after Stage 1-3 close + A1 baseline)."""
        self.close()
        self.assert_quiescent()
        self._start()

    def assert_quiescent(self) -> None:
        """Reject any live child or reparented orphan spawned by the candidate.

        When no worker is alive (between ``close()`` and ``respawn()``), any new
        direct zombie child of the conductor is also treated as stray so a rapid
        fork-and-exit loop cannot slip through the ``/proc`` scan window.
        """
        allowed: set[int] = set(self._conductor_allowed_pids or ())
        for pids in _ACTIVE_WORKER_PIDS.values():
            allowed.update(pids)
        if self._process is not None and self._process.pid is not None:
            allowed.add(self._process.pid)
            allowed.update(self._allowed_pids)
        live, direct_zombies = _process_tree(os.getpid())
        stray_live = live - allowed
        new_zombies = (
            direct_zombies - self._known_zombies - allowed
            if self._process is None
            else frozenset()
        )
        stray = stray_live | new_zombies
        if stray:
            for pid in stray_live:
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
            if stray_live:
                # Bounded wait so dying PIDs are not reported again on follow-up checks.
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    remaining, _ = _process_tree(os.getpid())
                    if not (remaining & stray_live):
                        break
                    time.sleep(0.01)
            for pid in stray:
                with contextlib.suppress(ChildProcessError, OSError):
                    os.waitpid(pid, os.WNOHANG)
            _, self._known_zombies = _process_tree(os.getpid())
            raise CandidateWorkerError(
                f"candidate created child processes: {sorted(stray)}"
            )

    def _assert_no_child_processes(self) -> None:
        self.assert_quiescent()

    def _receive(self, request_id: int, *, timeout_s: float | None = None) -> dict:
        if timeout_s is not None and not self._connection.poll(timeout_s):
            raise CandidateWorkerError("candidate worker response timed out")
        try:
            raw = self._connection.recv_bytes(1024 * 1024)
        except (EOFError, OSError) as exc:
            raise CandidateWorkerError(
                f"candidate worker exited with code {self._process.exitcode}"
            ) from exc
        try:
            response = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CandidateWorkerError(
                "candidate worker sent an invalid response"
            ) from exc
        if response.get("request_id") != request_id:
            raise CandidateWorkerError("candidate worker response id mismatch")
        if response.get("status") == "error":
            raise CandidateWorkerError(response.get("error", "candidate worker failed"))
        return response

    def _send(self, op: str, **payload) -> int:
        if not self._process.is_alive():
            raise CandidateWorkerError(
                f"candidate worker exited with code {self._process.exitcode}"
            )
        self._request_id += 1
        request_id = self._request_id
        try:
            self._connection.send({"request_id": request_id, "op": op, **payload})
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise CandidateWorkerError("candidate worker connection closed") from exc
        return request_id

    def _load_output(self, request_id: int, metadata: dict):
        import safetensors.torch as st

        count = metadata.get("count")
        kind = metadata.get("kind")
        if not isinstance(count, int) or count < 0:
            raise CandidateWorkerError("invalid candidate output count")
        if kind not in {"tensor", "tuple", "list"}:
            raise CandidateWorkerError("invalid candidate output kind")
        path = self._scratch / f"output-{request_id}.safetensors"
        if not path.is_file() or path.is_symlink():
            raise CandidateWorkerError("candidate worker produced no safe output file")
        tensors = st.load_file(str(path), device=str(self.device))
        path.unlink(missing_ok=True)
        none = metadata.get("none", [])
        if (
            not isinstance(none, list)
            or any(not isinstance(i, int) or i < 0 or i >= count for i in none)
            or (kind == "tensor" and none)
        ):
            raise CandidateWorkerError("invalid candidate output none positions")
        none_set = set(none)
        expected_keys = [
            f"output_{index}" for index in range(count) if index not in none_set
        ]
        if sorted(tensors) != sorted(expected_keys):
            raise CandidateWorkerError("candidate output tensor keys are invalid")
        outputs = [
            None
            if index in none_set
            else tensors[f"output_{index}"].clone().contiguous()
            for index in range(count)
        ]
        if kind == "tensor":
            if count != 1:
                raise CandidateWorkerError("single tensor output count is invalid")
            return outputs[0]
        if kind == "tuple":
            return tuple(outputs)
        return outputs

    def __call__(self, *args):
        request_id = self._send("call", args=tuple(args))
        response = self._receive(request_id)
        self._assert_no_child_processes()
        metadata = response["output"]
        result = self._load_output(request_id, metadata)
        if self._output_contract is not None:
            outputs = list(result) if isinstance(result, (tuple, list)) else [result]
            strided = metadata.get("strided", [])
            if not isinstance(strided, list) or any(
                not isinstance(i, int) or not 0 <= i < len(outputs) for i in strided
            ):
                raise CandidateWorkerError("invalid candidate output strided positions")
            found = self._output_contract.violations(args, outputs, strided)
            if found:
                raise CandidateWorkerError(
                    "candidate output breaks the definition: " + "; ".join(found)
                )
        return result

    def time_batch(
        self,
        input_factory,
        *,
        warmup: int,
        iters: int,
        capture_index: int | None,
    ):
        self._assert_no_child_processes()
        candidate_wall_ms = 0.0
        request_id = self._send(
            "time_batch",
            warmup=warmup,
            iters=iters,
        )
        pending_context = None
        selected_context = None
        next_call_index = 0
        awaiting_iteration = False
        while True:
            response = self._receive(request_id)
            status = response.get("status")
            if status == "need_input":
                call_index = response.get("call_index")
                expected_timed_index = (
                    next_call_index - _CUPTI_ESTIMATION_CALLS - warmup
                )
                if not 0 <= expected_timed_index < iters:
                    expected_timed_index = None
                if (
                    awaiting_iteration
                    or call_index != next_call_index
                    or response.get("timed_index") != expected_timed_index
                ):
                    raise CandidateWorkerError(
                        "candidate timing call sequence is invalid"
                    )
                try:
                    args, pending_context = input_factory(
                        call_index, expected_timed_index
                    )
                except BaseException:
                    self._process.terminate()
                    self._process.join(timeout=5.0)
                    self.close()
                    raise
                self._connection.send(
                    {
                        "request_id": request_id,
                        "call_index": call_index,
                        "args": tuple(args),
                    }
                )
                awaiting_iteration = True
                continue
            if status == "iteration_complete":
                self._assert_no_child_processes()
                timed_index = response.get("timed_index")
                expected_timed_index = (
                    next_call_index - _CUPTI_ESTIMATION_CALLS - warmup
                )
                if not 0 <= expected_timed_index < iters:
                    expected_timed_index = None
                if (
                    not awaiting_iteration
                    or response.get("call_index") != next_call_index
                    or timed_index != expected_timed_index
                ):
                    raise CandidateWorkerError(
                        "candidate timing call sequence is invalid"
                    )
                call_wall_ms = response.get("call_wall_ms")
                if (
                    not isinstance(call_wall_ms, (int, float))
                    or not math.isfinite(call_wall_ms)
                    or call_wall_ms < 0
                ):
                    raise CandidateWorkerError(
                        "candidate worker returned invalid wall time"
                    )
                candidate_wall_ms += float(call_wall_ms)
                capture = capture_index is not None and timed_index == capture_index
                if capture:
                    if selected_context is not None:
                        raise CandidateWorkerError(
                            "multiple timed reference contexts selected"
                        )
                    selected_context = pending_context
                pending_context = None
                awaiting_iteration = False
                next_call_index += 1
                continue
            if status != "timed_batch":
                raise CandidateWorkerError(
                    f"unexpected candidate timing response {status!r}"
                )
            self._assert_no_child_processes()
            values = [float(value) for value in response.get("measured_ms", [])]
            call_count = response.get("call_count")
            if len(values) != iters or any(
                not math.isfinite(value) or value <= 0 for value in values
            ):
                raise CandidateWorkerError("candidate worker returned invalid timings")
            if (
                awaiting_iteration
                or next_call_index != _CUPTI_ESTIMATION_CALLS + warmup + iters
                or call_count != next_call_index
            ):
                raise CandidateWorkerError("candidate timing call sequence is invalid")
            self._connection.send(
                {
                    "request_id": request_id,
                    "index": capture_index,
                }
            )
            completed = self._receive(request_id)
            output = (
                self._load_output(request_id, completed["output"])
                if capture_index is not None
                else None
            )
            if capture_index is not None and selected_context is None:
                raise CandidateWorkerError("timed reference context is missing")
            return (
                # Include all work in an eager batch, including uneven dispatches.
                statistics.fmean(values),
                "cupti",
                candidate_wall_ms,
                output,
                selected_context,
                values,
                call_count,
            )

    def time_graph(
        self,
        args: tuple,
        *,
        warmup: int,
        iters: int,
        rebind_args: tuple,
        keep_busy: bool = True,
        refresh: tuple = (),
    ):
        """Median graph replay time and the output after rebinding to `rebind_args`.

        The worker copies `rebind_args` into the captured buffers after timing,
        so the verified output comes from values that did not exist when the
        candidate was captured: the floating tensors, and the non-floating data
        inputs at the `refresh` positions. `keep_busy` runs the warmup floor first.
        """
        self._assert_no_child_processes()
        request_id = self._send(
            "time_graph",
            args=tuple(args),
            warmup=warmup,
            iters=iters,
            keep_busy=keep_busy,
        )
        response = self._receive(request_id)
        if response.get("status") != "need_rebind":
            raise CandidateWorkerError(
                f"unexpected candidate timing response {response.get('status')!r}"
            )
        self._connection.send(
            {"request_id": request_id, "args": tuple(rebind_args), "refresh": refresh}
        )
        response = self._receive(request_id)
        self._assert_no_child_processes()
        if response.get("status") != "timed_graph":
            raise CandidateWorkerError(
                f"unexpected candidate timing response {response.get('status')!r}"
            )
        values = [float(value) for value in response.get("measured_ms", [])]
        if len(values) != iters or any(
            not math.isfinite(value) or value <= 0 for value in values
        ):
            raise CandidateWorkerError(
                "candidate worker returned invalid graph timings"
            )
        return statistics.median(values), self._load_output(
            request_id, response["output"]
        )

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is None:
            return
        if process.is_alive():
            try:
                request_id = self._send("close")
                self._receive(request_id, timeout_s=5.0)
            except CandidateWorkerError:
                process.terminate()
        process.join(timeout=5.0)
        if process.is_alive():
            process.kill()
            # Killed, it runs no more code, but CUDA's teardown can outlast any bound;
            # a worker still exiting would be taken for a process the candidate left.
            process.join()
        try:
            self._connection.close()
        finally:
            _ACTIVE_WORKER_PIDS.pop(id(self), None)
            self._allowed_pids = frozenset()
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._process = None
            with contextlib.suppress(CandidateWorkerError):
                _, self._known_zombies = _process_tree(os.getpid())


def load_candidate(
    path: Path,
    module_name: str,
    device: torch.device,
    *,
    trusted: bool = False,
    output_contract=None,
) -> CandidateWorker:
    return CandidateWorker(
        path,
        module_name,
        device,
        trusted=trusted,
        output_contract=output_contract,
    )
