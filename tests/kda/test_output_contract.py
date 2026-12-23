# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every candidate call's outputs keep the definition's count, dtype and shape."""

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")

from kda.harness import candidate_worker
from kda.harness.output_contract import OutputContract

DEFINITION = {
    "axes": {
        "T": {"type": "var"},
        "H": {"type": "const", "value": 4},
        "D": {"type": "const", "value": 8},
    },
    "inputs": {
        "q": {"shape": ["T", "H", "D"], "dtype": "bfloat16"},
        "scale": {"shape": None, "dtype": "float32"},
    },
    "outputs": {
        "out": {"shape": ["T", "H", "D"], "dtype": "bfloat16"},
        "lse": {"shape": ["T", "H"], "dtype": "float32"},
    },
}


def _args(t=3):
    return (torch.zeros(t, 4, 8, dtype=torch.bfloat16), 0.5)


def _outs(t=3, out_dtype=torch.bfloat16):
    return [torch.zeros(t, 4, 8, dtype=out_dtype), torch.zeros(t, 4)]


def test_declared_outputs_pass():
    contract = OutputContract.from_definition(DEFINITION)
    assert contract.violations(_args(), _outs()) == []
    assert (
        contract.violations(_args(), [_outs()[0], None]) == []
    )  # optional output absent


@pytest.mark.parametrize(
    ("outputs", "words"),
    [
        (_outs(out_dtype=torch.float32), "is torch.float32, declared torch.bfloat16"),
        (_outs(t=5), "has shape [5, 4, 8], declared [3, 4, 8]"),
        (
            [torch.zeros(3, 4, 8, 1, dtype=torch.bfloat16), torch.zeros(3, 4)],
            "has shape [3, 4, 8, 1]",
        ),
        (_outs()[:1], "returns 1 outputs; the definition declares 2"),
    ],
)
def test_a_wrong_output_is_named(outputs, words):
    found = OutputContract.from_definition(DEFINITION).violations(_args(), outputs)
    assert any(words in f for f in found), found


def test_views_pass_unless_the_task_needs_dense_outputs():
    views = [
        torch.zeros(4, 3, 8, dtype=torch.bfloat16).transpose(0, 1),
        torch.zeros(3, 4),
    ]
    assert (
        OutputContract.from_definition(DEFINITION).violations(_args(), views, [0]) == []
    )
    dense = OutputContract.from_definition(DEFINITION, contiguous=True)
    assert "non-contiguous" in dense.violations(_args(), views, [0])[0]


def test_no_declared_outputs_means_no_contract():
    assert OutputContract.from_definition({"inputs": {}}) is None


def test_the_worker_refuses_a_call_that_breaks_the_contract(tmp_path):
    """The check sits on the call itself, so the holdout's calls are checked too."""
    device = torch.device("cpu")
    worker = object.__new__(candidate_worker.CandidateWorker)
    worker._scratch, worker.device = tmp_path, device
    worker._output_contract = OutputContract.from_definition(DEFINITION)
    returned = {}

    def send(op, **_):
        result = returned["value"]
        returned["meta"] = candidate_worker._write_outputs(
            result, device, tmp_path / "output-1.safetensors", save_file=st.save_file
        )
        return 1

    worker._send = send
    worker._receive = lambda request_id: {"output": returned["meta"]}
    worker._assert_no_child_processes = lambda: None
    returned["value"] = tuple(_outs())
    got = worker(*_args())
    assert got[0].dtype == torch.bfloat16
    returned["value"] = tuple(_outs(out_dtype=torch.float32))
    with pytest.raises(
        candidate_worker.CandidateWorkerError, match="declared torch.bfloat16"
    ):
        worker(*_args())
