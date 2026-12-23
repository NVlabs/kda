# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve KDA's async GPU job manager for one experiment cell.

    .venv/bin/python launcher/broker.py --cell <cell_dir>
        [--backend {docker,kcoral,slurm,native}]
        [--image <task runtime image>] [--gpu-indices 0,1]
        [--kcoral-url URL] [--slurm-config PATH] [--remote-datasets-dir PATH]
        [--native-python PATH] [--task-dir DIR]
        [--skills sm100-hardware,kernel-profiling --skills-root <cells_root>/.skills]

Listens on ``<cell>/.runs/gpu.sock`` and dispatches isolated workspace snapshots
through :class:`~kda.backends.jobs.JobManager` over the configured
:class:`~kda.backends.executor.GpuExecutor`.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
import signal
import sys
from pathlib import Path, PurePosixPath

from kda import docker_daemon, harness, skills
from kda.backends import (
    DockerExecutor,
    ExecutorConfigError,
    GpuExecutor,
    JobManager,
    KcoralExecutor,
    NativeExecutor,
    SlurmConfig,
    SlurmExecutor,
)
from kda.gpu_locks import parse_gpu_indices
from kda.tasks import resolve_task

log = logging.getLogger("kda-broker")


def _build_executor(args: argparse.Namespace) -> GpuExecutor:
    if args.backend == "docker":
        if not args.image:
            raise ExecutorConfigError("--backend docker requires --image")
        docker_daemon.select()
        return DockerExecutor(args.image, gpu_indices=args.gpu_indices)

    if args.backend == "native":
        python = args.native_python or Path(sys.executable)
        return NativeExecutor(python, gpu_indices=args.gpu_indices)

    if args.backend == "kcoral":
        if not args.kcoral_url:
            raise ExecutorConfigError("--backend kcoral requires --kcoral-url")
        return KcoralExecutor(
            args.kcoral_url,
            remote_datasets_dir=args.remote_datasets_dir,
        )

    if args.backend == "slurm":
        if args.slurm_config is None:
            raise ExecutorConfigError("--backend slurm requires --slurm-config")
        cfg = SlurmConfig.from_json(args.slurm_config)
        if args.remote_datasets_dir:
            cfg = dataclasses.replace(
                cfg, remote_datasets_root=args.remote_datasets_dir
            )
        return SlurmExecutor(cfg, image_override=args.image)

    raise ExecutorConfigError(f"unsupported backend: {args.backend!r}")


def _resolve_dataset_names(args: argparse.Namespace) -> tuple[str, ...] | None:
    if args.task_dir is not None:
        return resolve_task(args.task_dir).datasets
    return None


async def _main(
    cell: Path,
    executor: GpuExecutor,
    read_only: list[tuple[Path, PurePosixPath]],
    dataset_names: tuple[str, ...] | None,
) -> None:
    if not (cell / "repo").is_dir():
        await executor.aclose()
        raise SystemExit(f"broker: {cell} has no repo/ (not a staged cell)")
    sock = cell / ".runs" / "gpu.sock"
    if sock.exists():
        await executor.aclose()
        raise SystemExit(f"broker: {sock} already exists; stop the other broker first")

    manager = JobManager(
        executor,
        cell,
        read_only=read_only,
        dataset_names=dataset_names,
    )
    server = await manager.serve(sock)
    log.info("GPU job broker ready: %s (backend=%s)", sock, executor.backend)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
    finally:
        log.info("GPU job broker closing")
        await server.aclose()
        await executor.aclose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=("docker", "kcoral", "slurm", "native"),
        default="docker",
    )
    parser.add_argument("--image", default=None)
    parser.add_argument("--gpu-indices", type=parse_gpu_indices, default=None)
    parser.add_argument("--native-python", type=Path, default=None)
    parser.add_argument("--kcoral-url", default=None)
    parser.add_argument("--slurm-config", type=Path, default=None)
    parser.add_argument(
        "--remote-datasets-dir",
        "--kcoral-datasets-dir",
        dest="remote_datasets_dir",
        default=None,
    )
    parser.add_argument("--task-dir", type=Path, default=None)
    parser.add_argument(
        "--skills",
        type=skills.parse_skills,
        default=(),
        help="comma-separated skill names",
    )
    parser.add_argument(
        "--skills-root", type=Path, help="the experiment's skill snapshots"
    )
    args = parser.parse_args(argv)
    if args.skills and args.skills_root is None:
        parser.error("--skills needs --skills-root")

    cell = args.cell.resolve()
    try:
        read_only = (
            skills.skill_mounts(
                args.skills_root, args.skills, PurePosixPath("/workspace/repo")
            )
            if args.skills
            else []
        )
    except FileNotFoundError as error:
        parser.error(str(error))

    if (cell / "repo").is_dir():
        read_only += harness.harness_mounts(
            cell / "repo", PurePosixPath("/workspace/repo")
        )

    try:
        dataset_names = _resolve_dataset_names(args)
        executor = _build_executor(args)
    except (ExecutorConfigError, RuntimeError, ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    asyncio.run(_main(cell, executor, read_only, dataset_names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
