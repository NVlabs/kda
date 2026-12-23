# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from kda.judge.gpu_lease import NoGpuAvailable, exclusive_gpus


def _occ(foreign_on):
    return lambda gpu: [999] if gpu in foreign_on else []


def test_lease_skips_foreign_and_takes_clean(tmp_path):
    # GPU 0 has a foreign process; 1 is clean.
    with exclusive_gpus(
        gpu_indices=[0, 1, 2], lock_dir=tmp_path, occupancy=_occ({0})
    ) as gpu:
        assert gpu == [1]


def test_concurrent_lease_does_not_share_a_card(tmp_path):
    occ = _occ({0})
    with exclusive_gpus(gpu_indices=[0, 1, 2], lock_dir=tmp_path, occupancy=occ) as g1:
        assert g1 == [1]
        # a second lease must skip the held card (1) and take the next clean one (2)
        with exclusive_gpus(
            gpu_indices=[0, 1, 2], lock_dir=tmp_path, occupancy=occ
        ) as g2:
            assert g2 == [2]


def test_no_gpu_available_when_all_busy(tmp_path):
    with (
        pytest.raises(NoGpuAvailable),
        exclusive_gpus(gpu_indices=[0, 1], lock_dir=tmp_path, occupancy=lambda g: [1]),
    ):
        pass


def test_lease_waits_for_busy_gpu(tmp_path, monkeypatch):
    busy = True

    def occupancy(_gpu):
        return [1] if busy else []

    def release_gpu(_seconds):
        nonlocal busy
        busy = False

    monkeypatch.setattr("kda.judge.gpu_lease.time.sleep", release_gpu)
    with exclusive_gpus(
        gpu_indices=[0],
        lock_dir=tmp_path,
        occupancy=occupancy,
        wait_timeout_s=1.0,
    ) as gpu:
        assert gpu == [0]


def test_lock_released_after_block(tmp_path):
    occ = _occ(set())
    with exclusive_gpus(gpu_indices=[0], lock_dir=tmp_path, occupancy=occ) as g:
        assert g == [0]
    # after the block the lock is free again, so the same card leases
    with exclusive_gpus(gpu_indices=[0], lock_dir=tmp_path, occupancy=occ) as g:
        assert g == [0]


def test_raising_occupancy_does_not_leak_lock(tmp_path):
    def boom(gpu):
        raise RuntimeError("nvml boom")

    with (
        pytest.raises(RuntimeError),
        exclusive_gpus(gpu_indices=[0], lock_dir=tmp_path, occupancy=boom),
    ):
        pass
    # the lock must have been released, so a clean lease on the same card succeeds
    with exclusive_gpus(
        gpu_indices=[0], lock_dir=tmp_path, occupancy=lambda g: []
    ) as g:
        assert g == [0]


@pytest.mark.parametrize("count", [2, 4])
def test_group_lease_holds_all_cards_and_releases_on_error(tmp_path, count):
    from kda.gpu_locks import is_card_locked_elsewhere

    with (
        pytest.raises(RuntimeError, match="failed job"),
        exclusive_gpus(
            gpu_count=count,
            gpu_indices=range(count),
            lock_dir=tmp_path,
            occupancy=lambda g: [],
        ) as gpus,
    ):
        assert gpus == list(range(count))
        assert all(is_card_locked_elsewhere(gpu, tmp_path) for gpu in gpus)
        raise RuntimeError("failed job")
    assert all(not is_card_locked_elsewhere(gpu, tmp_path) for gpu in range(count))


def test_partial_group_is_released_before_waiting(tmp_path, monkeypatch):
    waited = []

    def sleep(_seconds):
        with exclusive_gpus(
            gpu_indices=[0], lock_dir=tmp_path, occupancy=lambda g: []
        ) as gpu:
            waited.extend(gpu)
        raise RuntimeError("stop waiting")

    monkeypatch.setattr("kda.judge.gpu_lease.time.sleep", sleep)
    with (
        pytest.raises(RuntimeError, match="stop waiting"),
        exclusive_gpus(
            gpu_count=2,
            gpu_indices=[0, 1],
            lock_dir=tmp_path,
            occupancy=_occ({1}),
            wait_timeout_s=1,
        ),
    ):
        pass
    assert waited == [0]


def test_concurrent_groups_never_overlap(tmp_path):
    kwargs = {
        "gpu_count": 2,
        "gpu_indices": range(4),
        "lock_dir": tmp_path,
        "occupancy": lambda g: [],
    }
    with exclusive_gpus(**kwargs) as first, exclusive_gpus(**kwargs) as second:
        assert set(first).isdisjoint(second)
        with pytest.raises(NoGpuAvailable), exclusive_gpus(**kwargs):
            pass


def test_slurm_discovery_resolves_cuda_ordinals_to_physical_cards(monkeypatch):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from kda.judge import gpu_lease

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    cards = {"GPU-first": 3, "GPU-second": 7}
    calls = []

    def probe(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps(["first", "second"]))

    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda value: cards[value],
        nvmlDeviceGetIndex=lambda handle: handle,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetUUID=lambda handle: next(
            uuid for uuid, index in cards.items() if index == handle
        ),
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(gpu_lease.subprocess, "run", probe)
    assert gpu_lease.visible_gpu_indices(cuda_python=Path("/opt/gpu/bin/python")) == [
        3,
        7,
    ]
    assert calls[0][0] == "/opt/gpu/bin/python"
    assert gpu_lease.cuda_visible_devices([3, 7]) == "GPU-first,GPU-second"


def test_empty_visible_devices_never_expands_to_host_gpus(monkeypatch):
    from kda.judge.gpu_lease import visible_gpu_indices

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert visible_gpu_indices() == []


def test_mig_slice_is_never_leased_as_a_physical_card(monkeypatch):
    import sys
    from types import SimpleNamespace

    from kda.judge.gpu_lease import visible_gpu_indices

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-slice,GPU-card")
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByUUID=lambda uuid: {"GPU-card": 4}.get(uuid, 0),
            nvmlDeviceGetIndex=lambda handle: handle,
        ),
    )
    assert visible_gpu_indices() == [4]


def test_slurm_allocation_that_cannot_be_resolved_never_expands(monkeypatch):
    import sys
    from pathlib import Path

    from kda.judge.gpu_lease import NoGpuAvailable, visible_gpu_indices

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(NoGpuAvailable, match="name them explicitly"):
        visible_gpu_indices(cuda_python=Path(sys.executable).with_name("no-python"))


@pytest.mark.parametrize("nvidia_visible", ["GPU-assigned", "void"])
def test_container_lease_preserves_uuid_when_cuda_renumbers_devices(
    monkeypatch, nvidia_visible
):
    import sys
    from types import SimpleNamespace

    from kda.judge import gpu_lease

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-assigned")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", nvidia_visible)
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByUUID=lambda uuid: 3,
            nvmlDeviceGetIndex=lambda handle: handle,
            nvmlDeviceGetHandleByIndex=lambda index: index,
            nvmlDeviceGetUUID=lambda handle: "GPU-assigned",
        ),
    )
    assert gpu_lease.visible_gpu_indices() == [3]
    assert gpu_lease.cuda_visible_devices([3]) == "GPU-assigned"


def test_gpu_uuids_follow_the_given_nvml_indices(monkeypatch):
    import sys
    from types import SimpleNamespace

    from kda.judge import gpu_lease

    uuids = {2: b"GPU-two", 5: "GPU-five"}  # older NVML bindings answer in bytes
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByIndex=lambda index: index,
            nvmlDeviceGetUUID=uuids.__getitem__,
        ),
    )
    assert gpu_lease.gpu_uuids([5, 2]) == ["GPU-five", "GPU-two"]
