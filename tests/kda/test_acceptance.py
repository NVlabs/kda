# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-output acceptance classes, judge-only rows and input materialization."""

import json

import pytest

torch = pytest.importorskip("torch")
from kda.harness import acceptance
from kda.harness import verify
from kda.harness.verify import verifier_from_spec
from kda.harness.workloads import workload_rows

DEFINITION = {
    "outputs": {"y": {}, "mean": {}, "rstd": {}, "err": {}, "maybe": {}},
    "acceptance": {
        "outputs": {
            "y": {"class": "near_exact", "max_ulp": 1, "min_identical": 0.9},
            "mean": {"class": "fp32_rel", "rtol": 1e-6, "floor_from": "inv:rstd"},
            "rstd": {"class": "exact", "valid_last": "rows"},
            "err": {"class": "bounded"},
            "maybe": {"class": "exact"},
        }
    },
}


def _outputs():
    y = torch.linspace(-4, 4, 256).to(torch.bfloat16)
    mean = torch.linspace(1, 2, 8)
    rstd = torch.ones(8)
    err = torch.zeros(16)
    return [y, mean, rstd, err, None]


def _reference():
    return [
        *(t if t is None else t.clone() for t in _outputs()),
        {"rows": 5, "bound": {"err": 0.5}},
    ]


def _verifier(definition):
    return verifier_from_spec(
        list(definition["outputs"]),
        definition["acceptance"]["outputs"],
        default_class=None,
        annotate_output_name=False,
    )


def _compare(got):
    return _verifier(DEFINITION)(got, _reference())


def test_identical_outputs_pass():
    assert _compare(_outputs())[0]


def test_an_output_naming_no_class_is_an_allclose_at_its_own_tolerance():
    spec = {"atol": 0.01, "rtol": 0.01}
    tolerant = {"outputs": {"y": {}}, "acceptance": {"outputs": {"y": spec}}}
    y = torch.linspace(1, 2, 8)
    assert _verifier(tolerant)([y * 1.005], [y])[0]
    assert not _verifier(tolerant)([y * 1.05], [y])[0]
    unnamed = {"outputs": {"y": {}}, "acceptance": {"outputs": {"y": {}}}}
    with pytest.raises(ValueError, match="no acceptance class and no tolerance"):
        _verifier(unnamed)


def _check(cls):
    return verifier_from_spec(["y"], {"y": {"class": cls}}, annotate_output_name=False)


def test_float64_is_checked_in_float64():
    """A finite float64 beyond float32's range is neither infinite nor equal to one."""
    nan, f64 = float("nan"), torch.float64
    ref = torch.tensor([1e300, 1.0], dtype=f64)
    assert not _check("allclose")(torch.tensor([1e200, 1.0], dtype=f64), ref)[0]
    ref = torch.tensor([1e100, nan], dtype=f64)
    got = torch.tensor([float("inf"), nan], dtype=f64)
    assert _check("exact")(got, ref)[-1] == "non-finite output"
    ref = torch.tensor([1e300, 1e300, nan], dtype=f64)
    got = torch.tensor([1e300, 1.1e300, nan], dtype=f64)
    assert _check("allclose")(got, ref)[-1] == "numerical mismatch"
    # Its norms neither vanish below float32's range nor overflow above float64's.
    tiny = torch.tensor([1e-50], dtype=f64)
    assert _check("allclose")(torch.zeros_like(tiny), tiny)[-1] == "degenerate output"
    rms = verifier_from_spec(
        ["y"],
        {"y": {"atol": 0.01, "rtol": 0.0, "scale_atol_by_rms": True}},
        annotate_output_name=False,
    )
    ref = torch.tensor([1e300, 1e300], dtype=f64)
    assert rms(torch.tensor([1e300, 1.2e300], dtype=f64), ref)[-1] == (
        "numerical mismatch"
    )
    one = torch.tensor([1.0], dtype=f64)
    assert verify.check_tensor_structure(torch.tensor([1e100], dtype=f64), one) is None
    ok, max_abs, _, _, _ = _check("exact")(one + 1e-9, one)
    assert not ok and max_abs == pytest.approx(1e-9)


def test_near_exact_counts_identity_on_finite_elements():
    ref = torch.cat([torch.full((990,), float("nan")), torch.linspace(1, 2, 10)])
    ref = ref.to(torch.bfloat16)
    got = ref.clone()
    got.view(torch.int16)[-1] += 1  # one finite element of ten one ulp away
    assert _check("near_exact")(got, ref)[-1] == "numerical mismatch"
    assert _check("near_exact")(ref.clone(), ref)[0]


def test_failure_diagnostics_follow_the_nan_rule():
    from kda.harness.bench_common import diagnose_outputs

    nan = float("nan")
    got, ref = torch.tensor([0.0, 1.0]), torch.tensor([nan, 1.0])
    (tensor,) = diagnose_outputs(got, ref, 0.01, 0.01)["tensors"]
    assert (tensor["matched"], tensor["non_finite"], tensor["max_abs"]) == (0.5, 1, 0)
    # Matched NaNs count nowhere: not in the share matched, a bin, or the norm.
    ref = torch.cat([torch.full((10_000,), nan), torch.ones(1)])
    got = torch.cat([torch.full((10_000,), nan), torch.full((1,), 1.1)])
    ids = torch.zeros(10_001, dtype=torch.long)

    def structure(index):
        return "y", {"all": (ids, ["one"])}

    (tensor,) = diagnose_outputs(got, ref, 0.01, 0.01, structure_fn=structure)[
        "tensors"
    ]
    assert (tensor["matched"], tensor["bins"]) == (0.0, {"all": {"one": 1.0}})
    got, ref = torch.tensor([nan, 2.0]), torch.tensor([1000.0, 1.0])
    (tensor,) = diagnose_outputs(got, ref, 0.01, 0.01)["tensors"]
    assert tensor["rel_l2"] == 1.0


def test_a_bound_broadcast_past_the_output_counts_its_own_elements():
    nan = float("nan")
    check = verifier_from_spec(["y"], {"y": {"class": "bounded"}})
    ref = torch.tensor([nan, 1.0, 1.0])
    bound = {"bound": {"y": torch.tensor([[0.01], [0.02]])}}
    ok, _, _, matched, _ = check(torch.tensor([nan, 1.0, 1.1]), (ref, bound))
    assert not ok and matched == 0.5


def test_nan_and_infinities_pass_only_where_the_reference_has_them():
    check = verifier_from_spec(
        ["y"], {"y": {"class": "exact"}}, annotate_output_name=False
    )
    nan, inf = float("nan"), float("inf")
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        ref = torch.tensor([nan, 1.0, 2.0]).to(dtype)
        assert check(torch.tensor([nan, 1.0, 2.0]).to(dtype), ref)[0]
        assert check(torch.tensor([0.0, 1.0, 2.0]).to(dtype), ref)[-1] == (
            "numerical mismatch"
        )
        assert check(torch.tensor([nan, nan, 2.0]).to(dtype), ref)[-1] == (
            "non-finite output"
        )
    ref = torch.tensor([inf, -inf, 1.0])
    assert check(torch.tensor([inf, -inf, 1.0]), ref)[0]
    assert check(torch.tensor([-inf, -inf, 1.0]), ref)[-1] == "numerical mismatch"


def test_near_exact_takes_one_ulp_on_a_few_elements_and_not_two():
    got = _outputs()
    bits = got[0].view(torch.int16).clone()
    bits[:10] += 1
    got[0] = bits.view(torch.bfloat16)
    assert _compare(got)[0]
    bits[:10] += 1
    got[0] = bits.view(torch.bfloat16)
    assert _compare(got)[-1] == "numerical mismatch"


def test_fp32_rel_takes_the_floor_of_another_output():
    got = _outputs()
    got[1] = got[1] + 5e-7  # within rtol * max(|ref|, 1 / rstd) = 1e-6 * 2
    assert _compare(got)[0]
    got[1] = got[1] + 1e-5
    assert not _compare(got)[0]


def test_valid_last_judges_only_the_rows_the_consumer_reads():
    got = _outputs()
    got[2] = got[2].clone()
    got[2][6] = 9.0  # padding past rows = 5
    assert _compare(got)[0]
    got[2][4] = 9.0
    assert not _compare(got)[0]


def test_bounded_takes_the_bound_the_reference_supplies():
    got = _outputs()
    got[3] = got[3] + 0.4
    assert _compare(got)[0]
    got[3] = got[3] + 0.2
    assert not _compare(got)[0]


def test_an_optional_output_must_be_absent_on_both_sides():
    got = _outputs()
    got[4] = torch.zeros(1)
    assert _compare(got)[-1] == "wrong number of outputs"


def test_workload_rows_mark_the_judge_only_rows(tmp_path):
    workloads = tmp_path / "workloads/family"
    workloads.mkdir(parents=True)
    row = {"workload": {"axes": {"n": 4}, "uuid": "u"}}
    visible = workloads / "op.jsonl"
    visible.write_text(json.dumps(row) + "\n")
    assert [r.get("hidden") for r in workload_rows(workloads, [visible.name])] == [
        False
    ]
    (workloads / "op.hidden.jsonl").write_text(json.dumps(row) + "\n")
    rows = workload_rows(workloads, [visible.name])
    assert [r.get("hidden") for r in rows] == [False, True]


def test_materialize_inputs_follows_the_definition():
    definition = {
        "inputs": {
            "x": {
                "shape": ["n", 4],
                "dtype": "bfloat16",
                "random": {"dist": "uniform"},
            },
            "eps": {"shape": [], "dtype": "float32"},
            "bias": {"shape": [4], "dtype": "float32", "optional": True},
        }
    }
    entry = {
        "suite": "official",
        "id": "w",
        "axes": {"n": 3},
        "raw": {"inputs": {"eps": {"type": "scalar", "value": 1e-6}}},
    }
    first = acceptance.materialize_inputs(definition, entry, torch.device("cpu"), "op")
    again = acceptance.materialize_inputs(definition, entry, torch.device("cpu"), "op")
    assert first[0].shape == (3, 4) and first[0].dtype == torch.bfloat16
    assert torch.equal(first[0], again[0])
    assert 0 <= float(first[0].min()) and float(first[0].max()) <= 1
    assert first[1:] == [1e-6, None]
