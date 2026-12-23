# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for KDA kernel benchmarks."""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path

import torch

from . import size_policy as _size_policy
from .graph_rebind import rebind as _rebind
from .verify import (
    DEFAULT_MAX_REL_L2 as _MAX_REL_L2,
)
from .verify import (
    DEFAULT_SCALE_ATOL_BY_RMS,
    AllCloseCheck,
    CompositeCheck,
    _effective_atol,
    _non_finite_mismatch,
    _scaled_norm,
    _slice_valid_last,
    _wide,
    compare_outputs,
    entry_verifier_overrides,
    make_verify_fn,
    normalize_outputs,
)

REPO_ROOT = Path(os.environ.get("BENCH_REPO_ROOT", Path(__file__).resolve().parents[2]))
TASK_ROOT = REPO_ROOT / "task"
DATASETS_ROOT = REPO_ROOT / "datasets"

# Consume the authoritative channel before a spawned candidate process can inherit
# either value. The conductor keeps them in memory; the untrusted worker imports
# this module with both variables absent from its environment.
_BENCH_OUTPUT_JSONL = os.environ.pop("BENCH_OUTPUT_JSONL", None)
_BENCH_INPUT_SECRET = os.environ.pop("BENCH_INPUT_SECRET", "")


def _deny_process_inspection() -> None:
    """Prevent a same-uid worker from reading the conductor's memory/environ."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    except (AttributeError, OSError) as exc:
        raise RuntimeError("cannot protect the benchmark conductor process") from exc
    if result != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, "cannot protect the benchmark conductor process")


TIMER_PROTOCOL = {
    "required_cupti_major": 13,
    "cold_l2_cache": True,
}


def env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw in (None, "") else raw


def choose_device(device_setting: str) -> torch.device:
    # CUDA initializes local IPC before the conductor becomes non-dumpable.
    # An offline fence's syscall supervisor cannot inspect that IPC after this
    # protection is enabled. No candidate is loaded until after device setup.
    torch.cuda.init()
    _deny_process_inspection()
    if device_setting != "auto":
        device = torch.device(device_setting)
        torch.cuda.set_device(device)
        return device

    rows = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    candidates = []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    # CUDA_VISIBLE_DEVICES names cards by index or by UUID.
    visible_ids = None
    if visible:
        visible_ids = [token.strip() for token in visible.split(",") if token.strip()]
    for row in rows:
        idx_s, uuid, mem_s, util_s = [part.strip() for part in row.split(",")]
        if (
            visible_ids is not None
            and idx_s not in visible_ids
            and uuid not in visible_ids
        ):
            continue
        local = (
            idx_s
            if visible_ids is None
            else next(token for token in visible_ids if token in (idx_s, uuid))
        )
        candidates.append((int(mem_s), int(util_s), int(idx_s), local))
    mem, util, idx, local = min(candidates)
    local_idx = visible_ids.index(local) if visible_ids is not None else idx
    device = torch.device(f"cuda:{local_idx}")
    torch.cuda.set_device(device)
    print(f"selected GPU cuda:{idx} (memory_used={mem} MiB, util={util}%)")
    return device


def load_json(path: Path):
    return json.loads(path.read_text())


def benchmark_tree_digest(root: Path = REPO_ROOT) -> str:
    """Hash the trusted benchmark tree while excluding per-evaluation state."""
    digest = hashlib.sha256()
    # ``datasets`` is the judge's read-only bind of the fetched real workloads;
    # the manifest inside the tree already pins their identity.
    ignored_roots = {
        "bench_results",
        "submission",
        "datasets",
    }
    files = (
        path
        for path in root.rglob("*")
        if path.is_file()
        and not ignored_roots.intersection(path.relative_to(root).parts)
        # Runtime JIT/cache dirs (~/.triton, ~/.cache, ~/.nv, .git, ...) live under
        # HOME=REPO_ROOT during evaluation; the trusted source tree has no hidden
        # top-level entries, so drop them all to stay equal to resource_digest.
        and not path.relative_to(root).parts[0].startswith(".")
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    )
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def seed_for_entry(namespace: str, entry: dict) -> int:
    """Return a seed unique to a workload and timed sample, mixed with the input
    secret."""
    material = [
        _BENCH_INPUT_SECRET,
        namespace,
        entry.get("suite"),
        entry.get("id"),
        entry.get("axes"),
        entry.get("_sample_index", 0),
    ]
    encoded = json.dumps(
        material, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % (2**32)


def load_workloads(path: Path, max_workloads: int):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if max_workloads > 0:
        rows = rows[:max_workloads]
    return rows


def _default_size_policy(task_root: Path | None = None) -> _size_policy.SizePolicy:
    return _size_policy.SizePolicy.load_from_task_toml(
        (task_root or TASK_ROOT) / "task.toml"
    )


def _entry_from_row(row):
    wl = row["workload"]
    generated = bool(row.get("generated"))
    axes = wl["axes"]
    uuid = wl.get("uuid", "")
    wid = uuid or "-".join(f"{k}{axes[k]}" for k in sorted(axes))
    entry = {
        "suite": row.get("suite") or ("large" if generated else "official"),
        "id": wid,
        "axes": axes,
        "raw": None if (generated and not wl.get("inputs")) else wl,
        "hidden": bool(row.get("hidden")),
    }
    if "size_class" in row:
        entry["size_class"] = row["size_class"]
    if "timed" in row:
        entry["timed"] = bool(row["timed"])
    if isinstance(row.get("tolerance"), dict):
        entry.update(row["tolerance"])
    return entry


def _row_size_class(row, policy: _size_policy.SizePolicy, task_name: str = "") -> str:
    return policy.classify(
        row["workload"]["axes"],
        row_size_class=row.get("size_class"),
        task_name=task_name or row.get("definition", ""),
    )


def _fast_size_mix(
    rows,
    count,
    *,
    size_policy: _size_policy.SizePolicy | None = None,
    task_name: str = "",
):
    """Pick ``count`` workloads balanced across ``size_class`` for the dev subset.

    Drawn from the WHOLE pool (generated included) so a kernel whose large shapes
    are all generated (e.g. DSA) still gets large coverage; small takes the odd
    extra since it is the cheaper regime. Deterministic: file order within each
    class, and a class that is short backfills from the other.
    """
    policy = size_policy if size_policy is not None else _default_size_policy()
    small = [
        r for r in rows if _row_size_class(r, policy, task_name) == _size_policy.SMALL
    ]
    large = [
        r for r in rows if _row_size_class(r, policy, task_name) == _size_policy.LARGE
    ]
    n_small = (count + 1) // 2
    n_large = count // 2
    picked = small[:n_small] + large[:n_large]
    if len(picked) < count:
        picked += (small[n_small:] + large[n_large:])[: count - len(picked)]
    chosen = {id(r) for r in picked}
    return [_entry_from_row(r) for r in rows if id(r) in chosen]


def make_entries(
    rows,
    *,
    include_official=True,
    include_large=True,
    max_official=0,
    fast_mix=0,
    size_policy: _size_policy.SizePolicy | None = None,
    task_name: str = "",
):
    """Build run_benchmark entries from dataset rows.

    ``suite`` preserves its original meaning: a generated row (``generated:
    true``, formerly a runtime-only large shape) has no input blobs, so its entry
    is ``suite="large"`` with ``raw=None`` and make_inputs produces the inputs
    deterministically at run time; every other dataset row is ``suite="official"``
    and keeps ``raw`` set so make_inputs loads its safetensors.
    ``include_large`` gates generated rows,
    ``include_official`` gates the rest, and ``max_official`` caps only the
    non-generated rows (a smoke-test knob). The small/large size split used for
    reporting is orthogonal and comes from the task's ``SizePolicy`` at run time.

    ``fast_mix`` (when > 0) overrides the gating knobs and returns a small dev
    subset balanced across ``size_class`` (see ``_fast_size_mix``), so the quick
    iteration set always exercises both a small and a large shape.
    """
    if fast_mix > 0:
        return _fast_size_mix(
            rows, fast_mix, size_policy=size_policy, task_name=task_name
        )
    entries = []
    official_used = 0
    for row in rows:
        generated = bool(row.get("generated"))
        if generated:
            if not include_large:
                continue
        else:
            if not include_official:
                continue
            if max_official > 0 and official_used >= max_official:
                continue
            official_used += 1
        entries.append(_entry_from_row(row))
    return entries


class EnvironmentMismatch(RuntimeError):
    """Raised when the captured benchmark environment is incomplete or invalid."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _module_tree_sha256(module_name: str) -> str:
    """Hash installed code/data that can affect a benchmark implementation."""
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return "missing"
    roots = [Path(path) for path in spec.submodule_search_locations or []]
    if not roots and spec.origin:
        roots = [Path(spec.origin)]
    files = []
    for root in roots:
        if root.is_file():
            files.append((root.name, root))
            continue
        files.extend(
            (str(path.relative_to(root)), path)
            for path in root.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
        )
    return _sha256_json(
        [
            (name, _sha256_file(path))
            for name, path in sorted(files, key=lambda row: row[0])
        ]
    )


def _python_packages_sha256() -> str:
    """Fingerprint the exact installed Python distribution inventory."""
    rows = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name", "").lower().replace("_", "-")
        direct_url = distribution.read_text("direct_url.json") or ""
        rows.append((name, distribution.version, direct_url))
    return _sha256_json(sorted(rows))


def _cupti_python_version() -> str:
    try:
        return importlib.metadata.version("cupti-python")
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def _flashinfer_identity() -> dict:
    """The FlashInfer version, whose CUPTI bench is the timer, and its TRT-LLM BMM cubin
    manifest (the MoE baseline's), recorded as unavailable where this FlashInfer has none."""
    try:
        version = str(importlib.import_module("flashinfer").__version__)
    except (AttributeError, ImportError) as exc:
        raise EnvironmentMismatch("cannot attest the FlashInfer version") from exc
    if not version:
        raise EnvironmentMismatch("cannot attest the FlashInfer version")
    try:
        artifacts = importlib.import_module("flashinfer.artifacts")
        bmm_path = str(artifacts.ArtifactPath.TRTLLM_GEN_BMM)
        bmm_checksum = str(artifacts.CheckSumHash.TRTLLM_GEN_BMM)
    except (AttributeError, ImportError):
        bmm_path = bmm_checksum = "unavailable"
    return {
        "python_version": version,
        "trtllm_gen_bmm_path": bmm_path or "unavailable",
        "trtllm_gen_bmm_manifest_sha256": bmm_checksum or "unavailable",
    }


def _require_cupti() -> str:
    """Fail before FlashInfer can take its internal CUDA-event fallback."""
    try:
        importlib.import_module("cupti.cupti")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "CUPTI Python bindings are unavailable; timer fallback is forbidden"
        ) from exc
    version = _cupti_python_version()
    try:
        major = int(version.split(".", 1)[0])
    except ValueError as exc:
        raise RuntimeError(f"invalid cupti-python version {version!r}") from exc
    required = TIMER_PROTOCOL["required_cupti_major"]
    if major < required:
        raise RuntimeError(
            f"cupti-python {version} is too old; CUPTI {required}+ is required and "
            "timer fallback is forbidden"
        )
    return version


def _nvcc_version() -> str:
    try:
        result = subprocess.run(
            ["nvcc", "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable:{type(exc).__name__}"
    return " ".join(result.stdout.split())


def _decode_nvml(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _physical_device_token(device: torch.device) -> str:
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return str(index)
    tokens = [token.strip() for token in visible.split(",")]
    if index >= len(tokens) or not tokens[index]:
        raise EnvironmentMismatch(
            f"cannot map {device} through CUDA_VISIBLE_DEVICES={visible!r}"
        )
    return tokens[index]


def _nvml_device_environment(device: torch.device) -> dict:
    """Capture device identity, configuration, and runtime state for audit."""
    try:
        import pynvml
    except Exception as exc:
        raise EnvironmentMismatch(
            "pynvml is required to identify the physical GPU"
        ) from exc

    pynvml.nvmlInit()
    try:
        token = _physical_device_token(device)
        if token.startswith(("GPU-", "MIG-")):
            handle = pynvml.nvmlDeviceGetHandleByUUID(token)
        elif token.isdigit():
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(token))
        else:
            raise EnvironmentMismatch(
                f"unsupported CUDA_VISIBLE_DEVICES token {token!r}"
            )

        def optional(call, *args):
            try:
                return call(handle, *args)
            except pynvml.NVMLError_NotSupported:
                # The device lacks the feature (GeForce has no ECC or MIG).
                return "not_supported"
            except pynvml.NVMLError:
                return "unavailable"

        pci = optional(pynvml.nvmlDeviceGetPciInfo)
        ecc = optional(pynvml.nvmlDeviceGetEccMode)
        mig = optional(pynvml.nvmlDeviceGetMigMode)
        gpu_uuid = _decode_nvml(pynvml.nvmlDeviceGetUUID(handle))
        if not gpu_uuid.startswith(("GPU-", "MIG-")):
            raise EnvironmentMismatch(f"NVML returned invalid GPU UUID {gpu_uuid!r}")
        return {
            "gpu_uuid": gpu_uuid,
            "nvml_gpu_name": _decode_nvml(pynvml.nvmlDeviceGetName(handle)),
            "pci_bus_id": pci if isinstance(pci, str) else _decode_nvml(pci.busId),
            "driver_version": _decode_nvml(pynvml.nvmlSystemGetDriverVersion()),
            "power_limit_mw": optional(pynvml.nvmlDeviceGetPowerManagementLimit),
            "max_sm_clock_mhz": optional(
                pynvml.nvmlDeviceGetMaxClockInfo, pynvml.NVML_CLOCK_SM
            ),
            "max_memory_clock_mhz": optional(
                pynvml.nvmlDeviceGetMaxClockInfo, pynvml.NVML_CLOCK_MEM
            ),
            "current_sm_clock_mhz": optional(
                pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_SM
            ),
            "current_memory_clock_mhz": optional(
                pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_MEM
            ),
            "performance_state": optional(pynvml.nvmlDeviceGetPerformanceState),
            "compute_mode": optional(pynvml.nvmlDeviceGetComputeMode),
            "ecc_mode_current_pending": list(ecc)
            if isinstance(ecc, (list, tuple))
            else ecc,
            "mig_mode_current_pending": list(mig)
            if isinstance(mig, (list, tuple))
            else mig,
        }
    finally:
        pynvml.nvmlShutdown()


def _cute_dsl_version() -> str:
    """The pinned CuTe-DSL (``nvidia-cutlass-dsl``) version.

    Recorded in the benchmark environment: a CuTe-DSL kernel's codegen — and thus
    its latency — can change across CuTe-DSL releases (e.g. the 4.5 -> 4.6 bump
    that changes some ``cute.arch`` spellings). Returns ``"unknown"``
    off the pinned environment.
    """
    import importlib.metadata as _md

    for dist in ("nvidia-cutlass-dsl", "nvidia_cutlass_dsl"):
        try:
            return _md.version(dist)
        except Exception:  # noqa: BLE001, S110 - try the next distribution alias.
            pass
    try:
        import cutlass

        return str(getattr(cutlass, "__version__", "unknown"))
    except Exception:  # noqa: BLE001 - version capture is best effort off-image.
        return "unknown"


def capture_environment(device: torch.device) -> dict:
    """Capture the exact hardware and software identity used by a frozen trace."""
    props = torch.cuda.get_device_properties(device)
    env = {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_bytes": props.total_memory,
        "multiprocessor_count": props.multi_processor_count,
        "l2_cache_size_bytes": getattr(props, "L2_cache_size", "unavailable"),
        "nvcc_version": _nvcc_version(),
        "cute_dsl_version": _cute_dsl_version(),
        "torch_cuda_version": str(torch.version.cuda or ""),
        "torch_version": str(torch.__version__),
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "libc": list(platform.libc_ver()),
        "python_packages_sha256": _python_packages_sha256(),
        "flashinfer_tree_sha256": _module_tree_sha256("flashinfer"),
        "flashinfer_identity": _flashinfer_identity(),
        "cupti_python_version": _cupti_python_version(),
        "runtime_environment": {
            name: os.environ.get(name, "")
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "NVIDIA_VISIBLE_DEVICES",
                "CUDA_MODULE_LOADING",
                "CUDA_LAUNCH_BLOCKING",
                "CUDA_CACHE_DISABLE",
                "CUBLAS_WORKSPACE_CONFIG",
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "CUDA_DEVICE_MAX_CONNECTIONS",
                "PYTORCH_CUDA_ALLOC_CONF",
            )
        },
    }
    env.update(_nvml_device_environment(device))
    # Recorded, not required: only a task built on CuTe-DSL needs it, like the BMM manifest.
    unattested = [
        key
        for key, value in env.items()
        if isinstance(value, str)
        and key != "cute_dsl_version"
        and (
            value in {"missing", "unknown", "unavailable"}
            or value.startswith("unavailable:")
        )
    ]
    if unattested:
        raise EnvironmentMismatch(
            f"cannot attest the complete frozen-baseline environment: {unattested}"
        )
    return env


def resolve_tensor_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return TASK_ROOT / p


# A row's real inputs are materialized for every call (fresh buffers for the
# anti-caching checks), but a file never changes: read each tensor once per
# device and hand out device-side copies. Least recently used tensors are
# dropped beyond this many bytes.
_SAFETENSOR_CACHE_BYTES = 16 << 30
_safetensor_cache: OrderedDict = OrderedDict()


def load_safetensor(spec: dict, device: torch.device) -> torch.Tensor:
    import safetensors.torch as st

    path = resolve_tensor_path(spec["path"])
    key = (str(path), spec["tensor_key"], str(device))
    tensor = _safetensor_cache.get(key)
    if tensor is None:
        tensor = st.load_file(str(path))[spec["tensor_key"]].contiguous()
        tensor = tensor.to(device=device)
        _safetensor_cache[key] = tensor
        cached = sum(t.numel() * t.element_size() for t in _safetensor_cache.values())
        while cached > _SAFETENSOR_CACHE_BYTES and len(_safetensor_cache) > 1:
            _, dropped = _safetensor_cache.popitem(last=False)
            cached -= dropped.numel() * dropped.element_size()
    else:
        _safetensor_cache.move_to_end(key)
    return tensor.clone()


def load_task_manifest(name: str, task_root: Path | None = None) -> dict:
    """Load a task-local dataset manifest from ``manifests/<name>.json`` or ``manifest.json``."""
    root = task_root or TASK_ROOT
    multi = root / "manifests" / f"{name}.json"
    single = root / "manifest.json"
    if multi.is_file():
        path = multi
    elif single.is_file():
        path = single
    else:
        raise FileNotFoundError(f"dataset manifest for {name!r} not found under {root}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("name") != name:
        raise ValueError(
            f"{path}: manifest name {manifest.get('name')!r} != expected {name!r}"
        )
    return manifest


def dataset_root(name: str, task_root: Path | None = None) -> Path:
    """``<BENCH_REPO_ROOT>/datasets/<name>`` once it matches the task's manifest.

    ``python -m kda.datasets fetch <name>`` downloads the pinned revision, checks
    every SHA-256 and writes ``.ready``; here only that marker and the file sizes
    are re-checked, so a missing or stale copy fails before any workload runs.
    """
    manifest = load_task_manifest(name, task_root=task_root)
    root = DATASETS_ROOT / name
    hint = (
        f"; run `python -m kda.datasets fetch {name}` on the host and expose the "
        f"checkout's datasets/ directory at {DATASETS_ROOT}"
    )
    marker = root / ".ready"
    if (
        not marker.is_file()
        or marker.read_text(encoding="utf-8").strip() != manifest["revision"]
    ):
        raise RuntimeError(f"dataset {name!r} is not ready at {root}{hint}")
    for rel, spec in manifest["files"].items():
        path = root / rel
        if not path.is_file() or path.stat().st_size != spec["size"]:
            raise RuntimeError(
                f"dataset {name!r}: {rel} is missing or has the wrong size{hint}"
            )
    return root


def load_dataset_tensors(path: Path, keys, device: torch.device) -> dict:
    """The named tensors of one safetensors file; keys the file lacks are skipped."""
    from safetensors import safe_open

    tensors = {}
    with safe_open(str(path), framework="pt", device=str(device)) as handle:
        present = set(handle.keys())
        for key in keys:
            if key in present:
                tensors[key] = handle.get_tensor(key).contiguous()
    return tensors


def load_kernel(path: Path, module_name: str = "candidate_kernel"):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load kernel from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.run


def load_candidate(
    path: Path,
    module_name: str,
    device: torch.device,
    *,
    trusted: bool = False,
    output_contract=None,
):
    """Load a candidate behind a spawned-process RPC boundary, fenced unless ``trusted``.
    ``output_contract`` is checked on every call's outputs."""
    from .candidate_worker import load_candidate as load_isolated_candidate

    return load_isolated_candidate(
        path,
        module_name,
        device,
        trusted=trusted,
        output_contract=output_contract,
    )


def load_solution_json(path: Path, package_name: str):
    data = load_json(path)
    root = Path(tempfile.mkdtemp(prefix=f"{package_name}_"))
    package_root = root / package_name
    package_root.mkdir(parents=True)
    (package_root / "__init__.py").write_text("")

    for source in data["sources"]:
        dst = package_root / source["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(source["content"])
        cur = dst.parent
        while cur != package_root.parent:
            init = cur / "__init__.py"
            if not init.exists():
                init.write_text("")
            if cur == package_root:
                break
            cur = cur.parent

    sys.path.insert(0, str(root))
    module = importlib.import_module(f"{package_name}.main")
    return module.run


def rand_tensor(shape, dtype, device, *, positive: bool = False):
    if dtype in (torch.float32, torch.float16, torch.bfloat16):
        if positive:
            return (
                torch.rand(shape, dtype=torch.float32, device=device) * 0.1 + 0.01
            ).to(dtype)
        return torch.randn(shape, dtype=dtype, device=device)
    if dtype is torch.float8_e4m3fn:
        return (
            torch.randn(shape, dtype=torch.float32, device=device)
            .clamp_(-2.0, 2.0)
            .to(dtype)
        )
    if dtype is torch.int32:
        return torch.randint(0, 1024, shape, dtype=dtype, device=device)
    raise ValueError(f"Unsupported dtype: {dtype}")


def clone_arg(arg):
    if isinstance(arg, torch.Tensor):
        return arg.clone()
    if isinstance(arg, tuple):
        items = [clone_arg(x) for x in arg]
        # A NamedTuple stays one: the reference may read its fields by name.
        return arg._make(items) if hasattr(arg, "_make") else tuple(items)
    if isinstance(arg, list):
        return [clone_arg(x) for x in arg]
    if isinstance(arg, dict):
        return {k: clone_arg(v) for k, v in arg.items()}
    return arg


def clone_args(args):
    return tuple(clone_arg(arg) for arg in args)


def _placement_iters(iters: int, placements: int) -> int:
    """Timed iterations per allocation: about ``iters`` in total, at least 3 each."""
    return max(min(iters, 3), iters // placements)


def _time_placements(time_one, placements: int) -> float:
    """Mean over ``placements`` fresh allocations of each one's time. A short
    kernel's time depends on where its inputs land, so one allocation is one
    draw. Only the first keeps the card busy; the rest follow it at once."""
    return statistics.fmean(
        time_one(index, keep_busy=index == 0) for index in range(placements)
    )


def _evaluated_once(fn):
    """``fn`` evaluated on its first call only, for a row whose inputs are the
    same on every call: later calls return the first result."""
    results = []

    def evaluate(*args):
        if not results:
            results.append(fn(*args))
        return results[0]

    return evaluate


def _graph_replay_reference_args(capture_args, rebind_args, refresh=()):
    """Return the values visible to the captured graph after worker rebind: the
    fresh ones where the worker copies them in (see :mod:`.graph_rebind`)."""
    return _rebind(
        capture_args, rebind_args, refresh, lambda captured, fresh: fresh, torch.Tensor
    )


def _reset_persisting_l2_cache() -> None:
    try:
        reset = torch.cuda.cudart().cudaCtxResetPersistingL2Cache
    except (AttributeError, RuntimeError):
        return
    result = reset()
    if isinstance(result, int) and result != 0:
        raise RuntimeError(f"cudaCtxResetPersistingL2Cache failed with {result}")


# A count of warmup calls is a few microseconds for a launch-bound kernel, too
# short to leave the idle state: on an idle B300 the first launches ran 2-6x
# slower for up to ~25 ms with the SM clock unchanged. Every timing therefore
# first keeps the card busy with the timed call for at least this long (the
# isolated candidate worker does the same, see candidate_worker.keep_card_busy).
_WARMUP_MIN_S = 0.1


def _keep_card_busy(invoke) -> None:
    """Run ``invoke`` for at least ``_WARMUP_MIN_S``, idling after every call
    for as long as it took, up to the deadline: back to back, a compute-bound
    kernel would push the card into its power cap instead."""
    deadline = time.perf_counter() + _WARMUP_MIN_S
    while (began := time.perf_counter()) < deadline:
        invoke()
        torch.cuda.synchronize()
        now = time.perf_counter()
        idle = now - began
        if now + idle > deadline:
            idle = deadline - now
        if idle > 0:
            time.sleep(idle)


def time_fn(
    fn,
    args,
    device,
    warmup: int,
    iters: int,
    use_cuda_graph: bool = True,
    *,
    aggregate=statistics.median,
    keep_busy=True,
):
    del device  # Kept in the shared timing API; CUPTI selects the active CUDA device.
    _reset_persisting_l2_cache()
    _require_cupti()
    flashinfer_testing = importlib.import_module("flashinfer.testing")
    if keep_busy:
        _keep_card_busy(lambda: fn(*args))

    def reject_fallback(*_args, **_kwargs):
        raise RuntimeError("FlashInfer attempted a non-CUPTI timer fallback")

    fallback_names = (
        "bench_gpu_time_with_cuda_event",
        "bench_gpu_time_with_cudagraph",
    )
    fallback_timers = {
        name: getattr(flashinfer_testing, name)
        for name in fallback_names
        if hasattr(flashinfer_testing, name)
    }
    try:
        for name in fallback_timers:
            setattr(flashinfer_testing, name, reject_fallback)
        times = [
            float(value)
            for value in flashinfer_testing.bench_gpu_time_with_cupti(
                fn=fn,
                dry_run_iters=warmup,
                repeat_iters=iters,
                input_args=tuple(args),
                cold_l2_cache=TIMER_PROTOCOL["cold_l2_cache"],
                use_cuda_graph=use_cuda_graph,
            )
        ]
    finally:
        for name, timer in fallback_timers.items():
            setattr(flashinfer_testing, name, timer)
    if not times or any(not math.isfinite(value) or value <= 0 for value in times):
        raise RuntimeError(f"CUPTI returned invalid timings: {times!r}")
    return aggregate(times), "cupti"


_BASELINE_DRIFT_TOLERANCE = 0.10
# Launch-bound baselines (a few microseconds) jitter by more than 10% between the
# A and B runs; a drift inside this absolute floor is timer noise, not a clock change.
_BASELINE_DRIFT_FLOOR_MS = 0.001


def _round3(value: float) -> float:
    return float(f"{value:.3g}") if math.isfinite(value) else value


def diagnose_outputs(
    candidate,
    baseline,
    atol: float,
    rtol: float,
    *,
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS,
    comparison: str = "absolute_or_relative",
    checks=None,
    structure_fn=None,
    reveal=False,
):
    """Describe where a failed candidate disagrees with the reference.

    Per returned tensor: matched ratio, relative L2 and max abs error (over the
    elements finite on both sides), the count of elements breaking the NaN/Inf
    rule, and the fraction of failing elements inside each structural bin the
    benchmark defines through ``structure_fn(index) -> (name, bins)`` with
    ``bins = {bin_name: (ids, labels)}`` (``ids`` an integer tensor of the
    tensor's shape). Fractions are rounded to 1% and no reference value or
    per-element difference is included, so the record describes the error
    pattern and nothing else. ``reveal`` adds the first failing coordinate; it is
    meant for runs without an input secret only, whose inputs the caller can
    regenerate.
    """
    cand = normalize_outputs(candidate)
    base = normalize_outputs(baseline)
    aux = base.pop() if base and isinstance(base[-1], dict) else {}
    fallback = AllCloseCheck(
        atol=atol, rtol=rtol, scale_atol_by_rms=scale_atol_by_rms, comparison=comparison
    )
    if isinstance(checks, Mapping):
        checks = tuple(checks.values())
    tensors = []
    for index, (got, ref) in enumerate(zip(cand, base)):
        if not isinstance(got, torch.Tensor) or tuple(got.shape) != tuple(ref.shape):
            continue
        name, bins = (
            (f"output[{index}]", {}) if structure_fn is None else structure_fn(index)
        )
        policy = checks[index] if isinstance(checks, tuple) else checks
        if isinstance(policy, CompositeCheck):
            # Show the first allclose component of a composite check.
            policy = next(
                (c for c in policy.checks if isinstance(c, AllCloseCheck)), None
            )
        if not isinstance(policy, AllCloseCheck):
            policy = fallback
        if policy.valid_last:
            got, ref, err = _slice_valid_last(got, ref, policy.valid_last, aux)
            if err:
                continue
        x = _wide(got)
        y = _wide(ref)
        # The verifier's rule: NaN and infinities where, and only where, the reference
        # has the same; the numbers compare the elements finite on both sides.
        mismatch = _non_finite_mismatch(x, y)
        ref_finite = torch.isfinite(y)
        finite = torch.isfinite(x) & ref_finite
        zeros = torch.zeros_like(y)
        error = torch.where(finite, x - y, zeros)
        abs_error = error.abs()
        _, ref_norm = _scaled_norm(torch.where(ref_finite, y, zeros))
        threshold = _effective_atol(
            policy.atol,
            policy.scale_atol_by_rms,
            ref_norm,
            int(ref_finite.sum().item()),
        )
        exceeds = mismatch | (
            finite
            & (
                (abs_error > threshold + policy.rtol * y.abs())
                if policy.comparison == "additive"
                else (abs_error > threshold)
                & (abs_error / (y.abs() + 1e-8) > policy.rtol)
            )
        )
        counted = finite | mismatch
        # The diagnostic L2 ratio uses finite pairs, even if a candidate produced a NaN.
        if bool(mismatch.any()):
            _, ref_norm = _scaled_norm(torch.where(finite, y, zeros))
        rel_l2 = _scaled_norm(error)[1] / ref_norm if ref_norm else float("inf")
        entry = {
            "name": name,
            "matched": _round3(
                1.0 - int(exceeds.sum().item()) / max(int(counted.sum().item()), 1)
            ),
            "rel_l2": _round3(rel_l2),
            "max_abs": _round3(
                float(abs_error[finite].max().item()) if bool(finite.any()) else 0.0
            ),
            "non_finite": int(mismatch.sum().item()),
            "bins": {},
        }
        for bin_name, (ids, labels) in bins.items():
            # ``ids`` may be broadcastable to the tensor (size-1 dims); the
            # failing elements are summed over those dims instead of expanding.
            ids = ids.to(exceeds.device)
            if policy.valid_last:
                ids = ids[..., : exceeds.shape[-1]]
            reduced = tuple(
                dim
                for dim in range(exceeds.dim())
                if ids.shape[dim] == 1 and exceeds.shape[dim] != 1
            )
            fails_per_cell = exceeds.sum(dim=reduced) if reduced else exceeds
            counted_per_cell = counted.sum(dim=reduced) if reduced else counted
            flat_ids = ids.reshape(-1)
            counts = torch.bincount(
                flat_ids,
                weights=counted_per_cell.reshape(-1).double(),
                minlength=len(labels),
            )
            fails = torch.bincount(
                flat_ids,
                weights=fails_per_cell.reshape(-1).double(),
                minlength=len(labels),
            )
            entry["bins"][bin_name] = {
                label: round(float(fails[i]) / float(counts[i]), 2)
                for i, label in enumerate(labels)
                if int(counts[i]) > 0
            }
        if reveal and bool(exceeds.any()):
            flat_index = int(torch.nonzero(exceeds.reshape(-1))[0].item())
            entry["first_failure"] = [
                int(v) for v in torch.unravel_index(torch.tensor(flat_index), got.shape)
            ]
        tensors.append(entry)
    return {"tensors": tensors}


def format_diagnostics(diagnostics: dict) -> list[str]:
    """Render ``diagnose_outputs`` output as indented text lines."""
    lines = []
    for tensor in diagnostics.get("tensors", []):
        lines.append(
            f"{tensor['name']}: matched={tensor['matched']} rel_l2={tensor['rel_l2']} "
            f"max_abs={tensor['max_abs']} non_finite={tensor['non_finite']}"
        )
        for bin_name, fractions in tensor.get("bins", {}).items():
            cells = " | ".join(
                f"{label} {frac:.2f}" for label, frac in fractions.items()
            )
            lines.append(f"  failing fraction by {bin_name}: {cells}")
        if "first_failure" in tensor:
            lines.append(f"  first failing element: {tensor['first_failure']}")
    return lines


def summarize(rows, group_axis: str, advisory: bool = False):
    """Print the run's summary; ``advisory`` labels its geomeans as a public-row
    view of a task scored on hidden shapes."""
    valid = [r for r in rows if r["passed"] and r["speedup"] and r["speedup"] > 0]
    print()
    print("Summary")
    print(f"  passed: {sum(r['passed'] for r in rows)}/{len(rows)}")
    # Failing workloads are reported explicitly and never counted as speedup 0;
    # they are simply excluded from the geomeans below.
    failed = [r for r in rows if not r["passed"]]
    if failed:
        kinds = {}
        for r in failed:
            kinds[r.get("status", "error")] = kinds.get(r.get("status", "error"), 0) + 1
        print("  failures: " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
        for r in failed:
            print(
                f"    FAIL [{r.get('status')}] {r['suite']}:{r['id']} {r.get('note')}"
            )
    if not valid:
        print("  no valid speedups")
        return

    def _geomean(vals):
        return math.exp(statistics.mean(math.log(s) for s in vals))

    speedups = [r["speedup"] for r in valid]
    print(f"  mean speedup: {statistics.mean(speedups):.4f}x")
    print(f"  min/max speedup: {min(speedups):.4f}x / {max(speedups):.4f}x")

    # Three headline geomeans split by size_class. The large geomean is the
    # primary ranking metric (production regime); the small geomean is a
    # reported guardrail for launch-overhead regressions; the all geomean is
    # kept for continuity. Refuse to summarize if any scored row is unclassified.
    unknown = [
        r for r in valid if r.get("size_class") not in _size_policy.VALID_SIZE_CLASSES
    ]
    if unknown:
        raise _size_policy.UnknownWorkload(
            f"{len(unknown)} scored workloads have no valid size_class; refusing to summarize"
        )
    large = [r["speedup"] for r in valid if r["size_class"] == _size_policy.LARGE]
    small = [r["speedup"] for r in valid if r["size_class"] == _size_policy.SMALL]
    primary, guardrail = (
        ("[advisory (public rows)]",) * 2 if advisory else ("[primary]", "[guardrail]")
    )
    print(f"  all geomean:   {_geomean(speedups):.4f}x (n={len(speedups)})")
    if large:
        print(f"  large geomean: {_geomean(large):.4f}x (n={len(large)})  {primary}")
    else:
        print(f"  large geomean: n/a (n=0)  {primary}")
    if small:
        print(f"  small geomean: {_geomean(small):.4f}x (n={len(small)})  {guardrail}")
    else:
        print(f"  small geomean: n/a (n=0)  {guardrail}")
    if group_axis:
        print(f"  by {group_axis}:")
        groups = {}
        for row in valid:
            groups.setdefault(row["axes"].get(group_axis), []).append(row)
        for value in sorted(groups):
            speedups_g = [r["speedup"] for r in groups[value]]
            print(
                f"    {value}: geo="
                f"{math.exp(statistics.mean(math.log(s) for s in speedups_g)):.4f}x "
                f"n={len(speedups_g)}"
            )
    sources = sorted({r["source_definition"] for r in rows if "source_definition" in r})
    if sources:
        print("  by source definition:")
        for source in sources:
            members = [r for r in rows if r.get("source_definition") == source]
            scored = [
                r["speedup"] for r in valid if r.get("source_definition") == source
            ]
            speed = f"{_geomean(scored):.4f}x" if scored else "n/a"
            print(
                f"    {source}: passed={sum(r['passed'] for r in members)}/{len(members)} geo={speed}"
            )


def _sampled_entry(entry: dict, sample_index: int) -> dict:
    return {**entry, "_sample_index": sample_index}


def _timed_verification_index(name: str, workload_id: str, trial: int, iters: int):
    key = _BENCH_INPUT_SECRET.encode() or b"local-benchmark-without-secret"
    message = f"{name}\0{workload_id}\0{trial}\0{iters}".encode()
    return (
        int.from_bytes(hmac.new(key, message, hashlib.sha256).digest()[:8], "big")
        % iters
    )


def _validated_baseline_median(before_ms: float, after_ms: float) -> float:
    """The baseline time from its A/B/A probes: their median, or, when they
    drift apart, the faster probe with a warning. A short baseline's time
    depends on where its fresh inputs land, so drift alone does not fail a
    row; taking the faster probe keeps a candidate that slows one probe from
    inflating the baseline."""
    drift = max(before_ms, after_ms) / min(before_ms, after_ms) - 1.0
    if (
        drift > _BASELINE_DRIFT_TOLERANCE
        and abs(before_ms - after_ms) > _BASELINE_DRIFT_FLOOR_MS
    ):
        print(
            f"WARNING: baseline A/B/A drift {drift:.1%} exceeds "
            f"{_BASELINE_DRIFT_TOLERANCE:.0%}: {before_ms:.6f} vs {after_ms:.6f} ms; "
            "using the faster probe",
            flush=True,
        )
        return min(before_ms, after_ms)
    return statistics.median((before_ms, after_ms))


def _time_isolated_candidate(
    *,
    name: str,
    workload_id: str,
    entry: dict,
    trial_index: int,
    make_inputs,
    candidate_fn,
    correctness_fn,
    device: torch.device,
    warmup: int,
    iters: int,
    atol: float,
    rtol: float,
    required_matched_ratio,
    max_rel_l2: float = _MAX_REL_L2,
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS,
    verifier=None,
    verify_fn=None,
    input_names=None,
    output_names=None,
    placements: int = 1,
    comparison: str = "absolute_or_relative",
    rebind_correctness_fn=None,
    use_cuda_graph: bool = True,
):
    """Gate correctness on fresh inputs, then score the task's chosen mode.

    Eager scoring takes its time from the post-selected, fresh-input batch.
    Only graph replay can safely reuse a fixed buffer during measurement.
    """
    need_inputs = verifier is not None
    sample_base = trial_index * (warmup + iters + 7)
    active_verify = verify_fn or make_verify_fn(
        verifier=verifier,
        compare_outputs_fn=compare_outputs,
        atol=atol,
        rtol=rtol,
        required_matched_ratio=required_matched_ratio,
        max_rel_l2=max_rel_l2,
        scale_atol_by_rms=scale_atol_by_rms,
        comparison=comparison,
        input_names=input_names,
        output_names=output_names,
    )

    def checked_batch(placement, count):
        index = (
            trial_index * placements + placement if not use_cuda_graph else trial_index
        )
        start = index * (warmup + count + 7)
        capture_index = (
            _timed_verification_index(name, workload_id, index, count)
            if correctness_fn is not None
            else None
        )

        def input_factory(call_index, timed_index):
            args = tuple(
                make_inputs(_sampled_entry(entry, start + call_index + 1), device)
            )
            reference_args = clone_args(args) if timed_index is not None else None
            # The inputs are made on the device: finish them here, or a large input's
            # generation is still running when the candidate's call starts and counts
            # against the wall-clock bound.
            torch.cuda.synchronize(device)
            return args, reference_args

        (
            measured_ms,
            timer,
            wall_ms,
            got,
            reference_args,
            times,
            call_count,
        ) = candidate_fn.time_batch(
            input_factory,
            warmup=warmup,
            iters=count,
            capture_index=capture_index,
        )
        repeated_work_ms = sum(times) * call_count / count
        if sum(times) > wall_ms + 5.0 or wall_ms > repeated_work_ms + 500.0:
            raise RuntimeError(
                "candidate timing violates the conductor wall-clock bound"
            )
        check = (True, 0.0, 0.0, 1.0, "ok")
        if capture_index is not None:
            # The private input copy never went to the worker. Clone the verifier's
            # view here so no per-call work reveals which output will be inspected.
            captured_raw_args = clone_args(reference_args) if need_inputs else None
            with torch.no_grad():
                ref = correctness_fn(*reference_args)
            torch.cuda.synchronize(device)
            check = active_verify(
                got,
                ref,
                entry=entry,
                inputs=captured_raw_args,
                is_rebind=False,
            )
        return measured_ms, timer, check

    if use_cuda_graph:
        _, timer, check = checked_batch(0, iters)
        if not check[0]:
            return 0.0, timer, check

    placement_times = []
    count = _placement_iters(iters, placements)
    for placement in range(placements):
        offset = sample_base + trial_index + 2000 * placement
        if use_cuda_graph:
            capture_args = tuple(
                make_inputs(_sampled_entry(entry, -(offset + 1000)), device)
            )
        else:
            # Never score repeated Python calls on the same objects. The worker
            # requests fresh inputs, checks storage reuse and returns a hidden sample.
            elapsed_ms, timer, check = checked_batch(placement, count)
            if not check[0]:
                return 0.0, timer, check

        rebind_entry = {**_sampled_entry(entry, -(offset + 2000)), "_rebind": True}
        rebind_args = tuple(make_inputs(rebind_entry, device))
        if use_cuda_graph:
            refresh = entry.get("rebind_refresh", ())
            # Snapshot the exact values the graph will see before sharing storage.
            verify_inputs = clone_args(
                _graph_replay_reference_args(capture_args, rebind_args, refresh)
            )
            elapsed_ms, output = candidate_fn.time_graph(
                capture_args,
                warmup=warmup,
                iters=count,
                rebind_args=rebind_args,
                keep_busy=placement == 0,
                refresh=refresh,
            )
        elif correctness_fn is not None:
            # Recheck deterministic file inputs with the task's perturbation too.
            verify_inputs = rebind_args
            output = candidate_fn(*clone_args(rebind_args))

        if correctness_fn is not None:
            reference_inputs = (
                clone_args(verify_inputs) if need_inputs else verify_inputs
            )
            with torch.no_grad():
                ref = (rebind_correctness_fn or correctness_fn)(*reference_inputs)
            torch.cuda.synchronize(device)
            check = active_verify(
                output,
                ref,
                entry=entry,
                inputs=verify_inputs if need_inputs else None,
                is_rebind=True,
            )
            if not check[0]:
                return 0.0, timer, check
        placement_times.append(elapsed_ms)
    return statistics.fmean(placement_times), timer, check


def run_benchmark(
    *,
    name: str,
    workloads: list,
    make_inputs,
    baseline_fn,
    candidate_fn,
    reference_fn=None,
    timing_baseline_fn=None,
    device: torch.device,
    warmup: int,
    iters: int,
    trials: int,
    atol: float,
    rtol: float,
    required_matched_ratio,
    group_axis: str,
    diagnose_fn=None,
    max_rel_l2: float = _MAX_REL_L2,
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS,
    verifier=None,
    input_names=None,
    output_names=None,
    placements: int = 1,
    comparison: str = "absolute_or_relative",
    timing_baseline_worker=None,
    timing_mode: str = "cuda_graph",
    size_policy: _size_policy.SizePolicy | None = None,
    holdout_fn=None,
    smoke_ids=None,
    advisory_summary: bool = False,
):
    """Run one kernel through the 4-stage progressive funnel and report geomeans.

    Stages execute in order within one GPU run:
      1. Smoke public correctness (``smoke_ids`` or first public workload,
         fails fast on first failure)
      2. Full public correctness (remaining official, real, stress, exact rows;
         runs all public rows before stopping if any failed)
      3. Private holdout (``hidden=True`` rows and optional ``holdout_fn``,
         fails fast on first failure)
      4. Performance timing & replay anti-cheat (closes candidate worker,
         measures live baselines A1 on a candidate-free GPU, respawns worker,
         runs candidate anti-cache + input rebind + CUPTI timing, then A2)

    Baseline and candidate timing only start once Stages 1-3 all pass, so broken
    submissions pay zero baseline-timing cost.

    Per-workload entry options:
      * ``timed`` (default ``True``): ``False`` runs correctness checks only.
      * ``hidden`` (default ``False``): ``True`` runs in Stage 3 with opaque
        reporting and no diagnostics.
      * ``reference_fn``: overrides ``reference_fn`` / ``baseline_fn`` for one
        workload (e.g. an fp64 exact recurrence on small probes).
      * ``atol``, ``rtol``, ``max_rel_l2``, ``required_matched_ratio``,
        ``comparison``, ``outputs``: per-entry verification overrides.

    Per-output verification can be supplied via ``verifier``
    (:mod:`kda.harness.verify`). The default is
    :func:`compare_outputs` (optionally annotated with ``output_names``).
    """
    from .pipeline import run_layered_benchmark

    return run_layered_benchmark(
        name=name,
        workloads=workloads,
        make_inputs=make_inputs,
        baseline_fn=baseline_fn,
        candidate_fn=candidate_fn,
        reference_fn=reference_fn,
        timing_baseline_fn=timing_baseline_fn,
        device=device,
        warmup=warmup,
        iters=iters,
        trials=trials,
        atol=atol,
        rtol=rtol,
        required_matched_ratio=required_matched_ratio,
        group_axis=group_axis,
        diagnose_fn=diagnose_fn,
        max_rel_l2=max_rel_l2,
        scale_atol_by_rms=scale_atol_by_rms,
        verifier=verifier,
        input_names=input_names,
        output_names=output_names,
        placements=placements,
        comparison=comparison,
        timing_baseline_worker=timing_baseline_worker,
        timing_mode=timing_mode,
        size_policy=size_policy,
        holdout_fn=holdout_fn,
        smoke_ids=smoke_ids,
        advisory_summary=advisory_summary,
    )


def _diagnose_failure(
    entry, failure, diagnose_fn, atol, rtol, scale_atol_by_rms, comparison, verifier
):
    """Diagnostics for a public workload's numerical failure; never raises.

    Coordinates are revealed only in runs without an input secret, whose inputs
    the caller can regenerate; secret-seeded (judge) runs get the coarse pattern
    alone.
    """
    args, got, ref = failure
    if got is None or ref is None:
        return None, None
    try:
        structure_fn = None if diagnose_fn is None else diagnose_fn(entry, args)
        if verifier is not None:
            verifier = verifier.with_overrides(entry_verifier_overrides(entry))
        return (
            diagnose_outputs(
                got,
                ref,
                atol,
                rtol,
                scale_atol_by_rms=entry.get("scale_atol_by_rms", scale_atol_by_rms),
                comparison=entry.get("comparison", comparison),
                checks=verifier.outputs if verifier is not None else None,
                structure_fn=structure_fn,
                reveal=not _BENCH_INPUT_SECRET,
            ),
            None,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics never mask the verdict.
        return None, f"{type(exc).__name__}: {exc}"


def _emit_output_jsonl(name: str, rows: list, *, accuracy: list | None = None) -> None:
    """Append one conductor-authenticated benchmark result object."""
    if not _BENCH_OUTPUT_JSONL:
        return
    result = {
        "op": name,
        "benchmarks_sha": benchmark_tree_digest(),
        "workload_count": len(rows),
        "nonce": secrets.token_hex(16),
        "rows": rows,
    }
    if accuracy is not None:
        result["accuracy"] = accuracy
    payload = json.dumps(
        result, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    result["hmac"] = hmac.new(
        _BENCH_INPUT_SECRET.encode(), payload, hashlib.sha256
    ).hexdigest()
    out = Path(_BENCH_OUTPUT_JSONL)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps(result, sort_keys=True) + "\n")
