# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The broker and the judge share ONE card-arbitration domain (AC-4)."""

import pytest

from kda import gpu_locks


def test_gpu_index_allowlist_is_normalized_and_validated():
    assert gpu_locks.normalize_gpu_indices(["4", 5, "6"]) == (4, 5, 6)
    assert gpu_locks.parse_gpu_indices("4, 5,6") == (4, 5, 6)
    with pytest.raises(ValueError, match="duplicate"):
        gpu_locks.parse_gpu_indices("4,4")
    with pytest.raises(ValueError, match="non-negative"):
        gpu_locks.parse_gpu_indices("-1")


def test_try_lock_card_is_exclusive_and_releasable(tmp_path):
    fd = gpu_locks.try_lock_card(3, tmp_path)
    assert fd is not None
    # a second acquire (a different process, here a different fd) is refused
    assert gpu_locks.try_lock_card(3, tmp_path) is None
    assert gpu_locks.is_card_locked_elsewhere(3, tmp_path) is True
    gpu_locks.unlock_card(fd)
    # once released the card is lockable again
    assert gpu_locks.is_card_locked_elsewhere(3, tmp_path) is False
    fd2 = gpu_locks.try_lock_card(3, tmp_path)
    assert fd2 is not None
    gpu_locks.unlock_card(fd2)


def test_foreign_pids_fails_open_on_probe_error():
    # An out-of-range index (or a GPU-less host) makes the NVML probe raise; the
    # helper must swallow it and return [] so the lease still functions rather
    # than crash. Deterministic on both CPU and GPU hosts.
    assert gpu_locks.foreign_pids(999_999) == []


def test_broker_and_judge_name_the_same_lock_file(tmp_path):
    from kda.judge import gpu_lease

    # The judge's exclusive_gpus and the shared helper must target one path, or the
    # two "domains" would silently diverge and co-tenant a card.
    assert gpu_locks.card_lock_path(5, tmp_path) == tmp_path / "gpu-5.lock"
    assert gpu_lease.card_lock_path is gpu_locks.card_lock_path


def test_judge_skips_a_card_locked_in_the_shared_domain(tmp_path):
    # A card the broker holds (via the shared lock) must be invisible to the judge.
    from kda.judge.gpu_lease import NoGpuAvailable, exclusive_gpus

    held = gpu_locks.try_lock_card(7, tmp_path)
    try:
        with (
            pytest.raises(NoGpuAvailable),
            exclusive_gpus(gpu_indices=[7], lock_dir=tmp_path, occupancy=lambda g: []),
        ):
            pass
    finally:
        gpu_locks.unlock_card(held)
    # after the broker releases it, the judge can lease the same card
    with exclusive_gpus(
        gpu_indices=[7], lock_dir=tmp_path, occupancy=lambda g: []
    ) as g:
        assert g == [7]
