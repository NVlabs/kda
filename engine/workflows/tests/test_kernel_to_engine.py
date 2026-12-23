# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local handoff and evidence checks. The fixture candidate must never execute."""

import hashlib
import json
import sys
from pathlib import Path

import pytest
from hmz.runtime.flowing.environments import local_env
from hmz.runtime.flowing.fakes import FakeAgentDriver, run_fake

sys.path.insert(0, str(Path(__file__).parents[1]))
import kernel_to_engine as flow
from kernel_to_engine.check import index, verify


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(root, name, value):
    (root / name).write_text(json.dumps(value))


@pytest.fixture
def packet(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    content = b"raise AssertionError('never import delivered code')"
    (sources / "kernel.py").write_bytes(content)
    artifact = sha(b"solution/kernel.py\0" + content + b"\0")
    write(
        tmp_path,
        "ledger.json",
        [
            {
                "kernel": "op",
                "submission_id": "s",
                "source": "authoritative",
                "correctness_passed": "True",
                "artifact_digest": artifact,
            }
        ],
    )
    (tmp_path / "diff").write_text("fixture patch")
    (tmp_path / "REPORT.md").write_text("Decision on the bundle")

    def notes(name):
        (tmp_path / name).write_text("local receipt")
        return {"summary": "reviewed", "evidence": [name]}

    candidate = {
        "solution": "sources",
        "files": ["kernel.py"],
        "submission": "s",
        "kernel": "op",
        "allow_fallback": ["tail"],
    }
    plan = dict(
        **notes("plan.log"),
        ledger="ledger.json",
        objective="ttft",
        direction="lower",
        protect=["rate"],
        candidates={"op": candidate},
    )
    route = {"artifact": artifact, "calls": 5, "hits": 4, "fallbacks": {"tail": 1}}
    pilot = dict(
        **notes("wire.log"),
        patch="diff",
        context=sha(b"engine"),
        ready={"op": dict(**route, correct=True)},
        excluded={},
    )
    common = {"context": sha(b"engine"), "workload": sha(b"requests"), "requests": 4, "errors": 0}
    stock = dict(**common, run="a", metrics={"ttft": 10, "rate": 50}, candidate_hits=0)
    patched = dict(
        **common,
        run="b",
        metrics={"ttft": 9, "rate": 51},
        routes={"op": route},
        patch_sha256=sha(b"fixture patch"),
    )
    compare = dict(
        **notes("speed.log"),
        decision="accept",
        quality="pass",
        guards="pass",
        pairs=[{"stock": stock, "patched": patched}],
    )
    return {"intake": plan, "pilot": pilot, "compare": compare}


async def check(root, packet):
    for stage, row in packet.items():
        write(root, stage.upper() + ".json", row)

    async def read(path):
        return (root / path).read_bytes()

    return await verify(read, "compare")


@pytest.mark.asyncio
async def test_counts_across_workloads(tmp_path, packet):
    import copy

    other = copy.deepcopy(packet["compare"]["pairs"][0])
    other["stock"]["run"] = "c"
    other["patched"]["run"] = "d"
    other["patched"]["routes"]["op"].update(calls=1, hits=0)
    packet["compare"]["pairs"].append(other)
    result = await check(tmp_path, packet)
    assert result["hits"] == {"op": 4} and result["decision"] == "accept"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad,why",
    [
        ("silent", "unaccounted"),
        ("fallback", "unexpected fallback"),
        ("zero", "never ran"),
        ("wrong", "different artifact"),
        ("missing", "bundle differs"),
        ("failed", "failed requests"),
        ("mismatch", "different request sets"),
        ("hardware", "contexts"),
        ("same", "reused run"),
        ("stock", "active in stock"),
        ("no gain", "no observed"),
        ("protected", "missing metric"),
        ("noise", "unverified"),
        ("quality", "unverified"),
        ("nonfinite", "finite"),
        ("no trial", "never ran"),
        ("pilot", "zero hits"),
        ("lost", "account"),
        ("accuracy", "correctness"),
        ("patch", "patch changed"),
        ("source", "source digest"),
        ("outside", "relative workspace"),
        ("missing report", "REPORT.md"),
    ],
)
async def test_false_success_rejected(tmp_path, packet, bad, why):
    trial = packet["compare"]
    pair = trial["pairs"][0]
    b = pair["patched"]
    route = b["routes"]["op"]
    if bad == "silent":
        route["calls"] += 1
    if bad == "fallback":
        route["fallbacks"] = {"silent": 1}
    if bad == "zero":
        route.update(calls=1, hits=0)
    if bad == "wrong":
        route["artifact"] = "0" * 64
    if bad == "missing":
        b["routes"].clear()
    if bad == "failed":
        b["errors"] = 1
    if bad == "mismatch":
        b["workload"] = "a" * 64
    if bad == "hardware":
        b["context"] = "b" * 64
    if bad == "same":
        b["run"] = "a"
    if bad == "stock":
        pair["stock"]["candidate_hits"] = 1
    if bad == "no gain":
        b["metrics"]["ttft"] = 11
    if bad == "protected":
        del b["metrics"]["rate"]
    if bad == "noise":
        trial["guards"] = "unknown"
    if bad == "quality":
        trial["quality"] = "fail"
    if bad == "nonfinite":
        b["metrics"]["ttft"] = float("nan")
    if bad == "no trial":
        trial["pairs"] = []
    if bad == "pilot":
        packet["pilot"]["ready"]["op"].update(calls=1, hits=0)
    if bad == "lost":
        packet["pilot"]["ready"] = {}
    if bad == "accuracy":
        packet["pilot"]["ready"]["op"]["correct"] = False
    if bad == "patch":
        (tmp_path / "diff").write_text("stale")
    if bad == "source":
        (tmp_path / "sources/kernel.py").write_text("changed")
    if bad == "outside":
        packet["intake"]["evidence"] = ["../key"]
    if bad == "missing report":
        (tmp_path / "REPORT.md").unlink()
    with pytest.raises((ValueError, FileNotFoundError), match=why):
        await check(tmp_path, packet)


async def execute(root, packet, votes, *, record=None, change=None, **params):
    votes = iter(votes)

    def engineer(prompt, **_):
        if prompt.startswith("Cleanup only."):
            (root / "RELEASE.md").write_text("released")
            return "Done"
        phase = prompt.split("Current phase: ")[1].split(".")[0]
        if record is not None:
            record.append("write:" + phase)
        if change:
            change(phase, packet)
        write(root, phase.upper() + ".json", packet[phase])
        return "Done"

    def reviewer(prompt, **_):
        assert "No writes" in prompt
        phase = prompt.split("review of ")[1].split(".")[0]
        if record is not None:
            record.append("review:" + phase)
        return json.dumps({"decision": next(votes), "evidence": "see raw measurements", "action": "check it"})

    agents = {
        "engineer": FakeAgentDriver("codex", reply=engineer, model="a"),
        "reviewer": FakeAgentDriver("claude", reply=reviewer, model="b"),
    }
    result = await run_fake(
        flow.kernel_to_engine, "integrate", agents=agents, local=local_env(root), params=params
    )
    phases = []
    for session in agents["engineer"].sessions:
        stages = {prompt.split("Current phase: ")[1].split(".")[0] for prompt in session.prompts}
        assert len(stages) == 1
        phases.extend(stages)
    assert len(phases) == len(set(phases))
    return result


@pytest.mark.asyncio
async def test_batch_review_and_partial_return(tmp_path, packet):
    packet["intake"]["candidates"]["other"] = packet["intake"]["candidates"]["op"]
    packet["pilot"]["excluded"]["other"] = "return to KDA with the failing input"
    record = []
    result = await execute(tmp_path, packet, ["pass", "fix", "pass", "pass"], record=record)
    assert "compare: accept" in result
    assert record == [
        "write:intake",
        "review:intake",
        "write:pilot",
        "review:pilot",
        "write:pilot",
        "review:pilot",
        "write:compare",
        "review:compare",
    ]
    assert flow.Reviewer._permission.preset == "read-only" and not flow.Reviewer._permission.network


@pytest.mark.asyncio
async def test_failed_mechanical_gate_precedes_reviewer(tmp_path, packet):
    packet["pilot"]["ready"]["op"]["hits"] = 0
    record = []
    with pytest.raises(ValueError, match="unaccounted"):
        await execute(tmp_path, packet, ["pass"], record=record, repairs=0)
    assert record == ["write:intake", "review:intake", "write:pilot"]
    assert (tmp_path / "RELEASE.md").exists()


@pytest.mark.asyncio
async def test_offline_and_resume(tmp_path, packet):
    assert "intake" in await execute(tmp_path, packet, ["pass"], through="intake")
    assert not (tmp_path / "PILOT.json").exists()
    await execute(tmp_path, packet, ["pass"], through="pilot", after_review="k2e-review/intake-0.json")
    assert not (tmp_path / "COMPARE.json").exists()
    (tmp_path / "plan.log").write_text("changed underneath the same JSON")
    with pytest.raises(ValueError, match="stale"):
        await execute(tmp_path, packet, [], after_review="k2e-review/pilot-0.json")


@pytest.mark.asyncio
async def test_stale_approval_cannot_skip_failure(tmp_path, packet):
    await execute(tmp_path, packet, ["pass", "pass"], through="pilot")
    with pytest.raises(ValueError, match="blocked"):
        await execute(tmp_path, packet, ["blocked"], after_review="k2e-review/intake-0.json")
    with pytest.raises(ValueError, match="superseded"):
        await execute(tmp_path, packet, [], after_review="k2e-review/pilot-0.json")


@pytest.mark.asyncio
async def test_no_eligible_candidates_stop_cleanly(tmp_path, packet):
    packet["pilot"].update(patch=None, ready={}, excluded={"op": "no eligible traffic"})
    result = await execute(tmp_path, packet, ["pass", "pass"])
    assert "no candidates advanced" in result and not (tmp_path / "COMPARE.json").exists()


@pytest.mark.asyncio
async def test_inconclusive_is_a_valid_outcome(tmp_path, packet):
    packet["compare"].update(decision="inconclusive", quality="unknown", guards="unknown", pairs=[])
    assert "inconclusive" in await execute(tmp_path, packet, ["pass"] * 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change,error",
    [
        ({"correctness_passed": False}, "passing authoritative"),
        ({"source": "dev"}, "passing authoritative"),
        ({"kernel": "other"}, "matching submission"),
        ({"submission_id": "other"}, "matching submission"),
        ({"artifact_digest": "a" * 64}, "source digest"),
    ],
)
async def test_requires_matching_kda_result(tmp_path, packet, change, error):
    path = tmp_path / "ledger.json"
    data = json.loads(path.read_text())
    data[0].update(change)
    write(tmp_path, "ledger.json", data)
    with pytest.raises(ValueError, match=error):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_ledger_csv_and_no_effect_on_active_traffic(tmp_path, packet):
    import copy
    import csv

    row = json.loads((tmp_path / "ledger.json").read_text())[0]
    with (tmp_path / "ledger.csv").open("w") as f:
        w = csv.DictWriter(f, list(row))
        w.writeheader()
        w.writerow(row)
    packet["intake"]["ledger"] = "ledger.csv"
    assert (await check(tmp_path, packet))["active"] == {"op": row["artifact_digest"]}
    baseline = packet["compare"]["pairs"][0]
    idle = copy.deepcopy(baseline)
    idle["stock"]["run"] = "idle-a"
    idle["patched"]["run"] = "idle-b"
    idle["patched"]["routes"]["op"].update(calls=1, hits=0)
    baseline["patched"]["metrics"]["ttft"] = 12
    packet["compare"]["pairs"].append(idle)
    with pytest.raises(ValueError, match="no observed improvement"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_index_never_picks_ambiguous_results(tmp_path, packet):
    target = tmp_path / "delivered/op"
    target.mkdir(parents=True)
    (tmp_path / "sources").rename(target / "solution")
    ledger = tmp_path / "ledger.json"

    async def build():
        async def read(path):
            return (tmp_path / path).read_bytes()

        return await index(tmp_path, read, "ledger.json", "delivered")

    data = await build()
    assert data["candidates"]["op"] == {
        "solution": "delivered/op/solution",
        "files": ["kernel.py"],
        "submission": "s",
    }
    row = json.loads(ledger.read_text())[0]
    write(tmp_path, "ledger.json", [row, dict(row, submission_id="second")])
    data = await build()
    assert not data["candidates"] and data["unresolved"]["op"].startswith("2 ")
    (target / "solution/kernel.py").write_text("unjudged")
    assert (await build())["unresolved"]["op"].startswith("0 ")


@pytest.mark.asyncio
async def test_same_but_different_from_pilot(tmp_path, packet):
    for side in packet["compare"]["pairs"][0].values():
        side["context"] = sha(b"different model")
    with pytest.raises(ValueError, match="contexts"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_repair_only_the_bad_stage(tmp_path, packet):
    pilot = packet["pilot"]["ready"]["op"]
    attempts = []

    def disrupt(stage, data):
        if stage == "pilot":
            pilot["calls"] = 6 if not attempts else 5
            attempts.append(1)

    result = await execute(tmp_path, packet, ["pass"] * 3, change=disrupt)
    assert len(attempts) == 2 and "compare: accept" in result
    assert json.loads((tmp_path / "k2e-review/pilot-0.json").read_text())["decision"] == "fix"


@pytest.mark.asyncio
async def test_rejected_bundle_is_not_promoted(tmp_path, packet):
    packet["compare"].update(decision="reject", quality="fail", pairs=[])
    assert "compare: reject" in await execute(tmp_path, packet, ["pass"] * 3)


@pytest.mark.asyncio
async def test_intake_rejection_stops_before_pilot(tmp_path, packet):
    packet["intake"].update(ledger=None, candidates={}, excluded={"op": "unsafe synchronization"})
    result = await execute(tmp_path, packet, ["pass"])
    assert "no candidates advanced" in result
    assert not (tmp_path / "PILOT.json").exists()


@pytest.mark.asyncio
async def test_rejected_static_review_does_not_launch_pilot(tmp_path, packet):
    with pytest.raises(ValueError, match="intake cannot advance"):
        await execute(tmp_path, packet, ["blocked"])
    assert not (tmp_path / "PILOT.json").exists()
    assert not (tmp_path / "RELEASE.md").exists()


@pytest.mark.asyncio
async def test_new_intake_invalidates_old_pilot(tmp_path, packet):
    await execute(tmp_path, packet, ["pass", "pass"], through="pilot")
    await execute(tmp_path, packet, ["pass"], through="intake")
    with pytest.raises(ValueError, match="stale"):
        await execute(tmp_path, packet, [], after_review="k2e-review/pilot-0.json")


def correctness_only(packet):
    plan = packet["intake"]
    for key in ("objective", "direction", "protect"):
        del plan[key]
    result = packet["compare"]
    result["decision"] = "verified"
    del result["guards"]
    for run in result["pairs"][0].values():
        del run["metrics"]


@pytest.mark.asyncio
async def test_correctness_only_needs_real_use_and_verified_quality(tmp_path, packet):
    correctness_only(packet)
    assert (await check(tmp_path, packet))["decision"] == "verified"
    result = packet["compare"]
    for quality in ("fail", "unknown"):
        result["quality"] = quality
        with pytest.raises(ValueError, match="unverified"):
            await check(tmp_path, packet)
    result.update(quality="pass", decision="accept")
    with pytest.raises(ValueError, match="performance objective"):
        await check(tmp_path, packet)
    result.update(decision="verified", pairs=[])
    with pytest.raises(ValueError, match="never ran"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_cannot_drop_objective_or_change_limit_after_approval(tmp_path, packet):
    packet["compare"]["decision"] = "verified"
    with pytest.raises(ValueError, match="correctness-only"):
        await check(tmp_path, packet)
    plan = packet["intake"]
    del plan["direction"]
    with pytest.raises(ValueError, match="objective and direction"):
        await check(tmp_path, packet)
    plan.update(direction="lower", protect={"rate": {"direction": "higher", "max_regression": 2}})
    await execute(tmp_path, packet, ["pass"], through="intake")
    plan["protect"]["rate"]["max_regression"] = 10
    write(tmp_path, "INTAKE.json", plan)
    with pytest.raises(ValueError, match="stale"):
        await execute(tmp_path, packet, [], after_review="k2e-review/intake-0.json")


@pytest.mark.asyncio
@pytest.mark.parametrize("direction,within,over", [("higher", 48, 47), ("lower", 52, 53)])
async def test_limits_are_inclusive_and_observations_are_not_vetoes(
    tmp_path, packet, direction, within, over
):
    plan = packet["intake"]
    plan["protect"] = {"rate": {"direction": direction, "max_regression": 2}}
    result = packet["compare"]
    pair = result["pairs"][0]
    pair["stock"]["metrics"]["other"] = 10
    pair["patched"]["metrics"].update(rate=within, other=1000)
    assert (await check(tmp_path, packet))["decision"] == "accept"
    pair["patched"]["metrics"]["rate"] = over
    with pytest.raises(ValueError, match="agreed regression limit"):
        await check(tmp_path, packet)
    result.update(decision="reject", guards="fail")
    assert (await check(tmp_path, packet))["decision"] == "reject"
    del result["guards"]
    with pytest.raises(ValueError, match="missing guard"):
        await check(tmp_path, packet)


def add_pair(packet, run, value):
    import copy

    pairs = packet["compare"]["pairs"]
    pair = copy.deepcopy(pairs[0])
    pair["stock"]["run"] = run + "-stock"
    pair["patched"]["run"] = run + "-patched"
    pair["patched"]["metrics"]["ttft"] = value
    pairs.append(pair)
    return pair


@pytest.mark.asyncio
async def test_one_win_cannot_mask_two_large_losses(tmp_path, packet):
    add_pair(packet, "b", 100)
    add_pair(packet, "c", 100)
    with pytest.raises(ValueError, match="no observed improvement"):
        await check(tmp_path, packet)
    packet["intake"]["direction"] = "higher"
    assert (await check(tmp_path, packet))["decision"] == "accept"


@pytest.mark.asyncio
async def test_paired_aggregation_includes_idle_regressions(tmp_path, packet):
    add_pair(packet, "b", 9)
    third = add_pair(packet, "c", 100)
    third["patched"]["routes"]["op"].update(calls=0, hits=0, fallbacks={})
    assert (await check(tmp_path, packet))["decision"] == "accept"
    packet["intake"]["aggregation"] = "mean"
    with pytest.raises(ValueError, match="no observed improvement"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_only_expected_sites_on_each_target(tmp_path, packet):
    plan = packet["intake"]["candidates"]
    pilot = packet["pilot"]["ready"]
    plan["one"] = dict(plan["op"], target="first")
    plan["two"] = dict(plan["op"], target="second")
    pilot.update(one=pilot["op"], two=pilot["op"])
    a = packet["compare"]["pairs"][0]
    b = add_pair(packet, "b", 9)
    for pair, target, name in [(a, "first", "one"), (b, "second", "two")]:
        pair["target"] = target
        routes = pair["patched"]["routes"]
        routes[name] = routes["op"]
    assert (await check(tmp_path, packet))["hits"] == {"op": 8, "one": 4, "two": 4}
    a["target"] = "unknown"
    with pytest.raises(ValueError, match="unknown target"):
        await check(tmp_path, packet)
    a["target"] = "first"
    routes = a["patched"]["routes"]
    routes["two"] = routes["op"]
    with pytest.raises(ValueError, match="bundle differs"):
        await check(tmp_path, packet)
    del routes["two"], routes["op"]
    with pytest.raises(ValueError, match="bundle differs"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_skip_only_unused_fallback_counters(tmp_path, packet):
    route = packet["compare"]["pairs"][0]["patched"]["routes"]["op"]
    route["fallbacks"] = dict(route["fallbacks"], unexpected=0)
    assert (await check(tmp_path, packet))["hits"] == {"op": 4}
    route["fallbacks"]["unexpected"] = 1
    route["calls"] += 1
    with pytest.raises(ValueError, match="unexpected fallback"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_reviewed_followups_are_derived_without_extra_turns(tmp_path, packet):
    correctness_only(packet)
    packet["compare"]["followups"] = [
        {"idea": "Capture longer prefixes", "evidence": "wire.log", "check": "Compare eager counts"}
    ]
    steps = []
    result = await execute(tmp_path, packet, ["pass"] * 3, record=steps)
    assert "verified" in result and "NEXT_STEPS.md" in result
    assert len(steps) == 6
    notes = (tmp_path / "NEXT_STEPS.md").read_text()
    assert all(
        s in notes for s in ("Capture longer prefixes", "wire.log", "Compare eager counts", "compare-0.json")
    )
    receipt = json.loads((tmp_path / "k2e-review/compare-0.json").read_text())
    assert receipt["checked"]["followups"] == packet["compare"]["followups"]


@pytest.mark.asyncio
async def test_no_invented_or_unapproved_followups(tmp_path, packet):
    notes = tmp_path / "NEXT_STEPS.md"
    packet["compare"]["followups"] = [{"idea": "Try fusion", "evidence": "absent", "check": "Time it"}]
    with pytest.raises(ValueError, match="uncited follow-up"):
        await execute(tmp_path, packet, ["pass", "pass"], repairs=0)
    assert not notes.exists()
    packet["compare"]["followups"][0]["evidence"] = "speed.log"
    with pytest.raises(ValueError, match="blocked"):
        await execute(tmp_path, packet, ["blocked"], after_review="k2e-review/pilot-0.json")
    assert not notes.exists()
    packet["compare"].update(decision="inconclusive", followups=[])
    await execute(tmp_path, packet, ["pass"], after_review="k2e-review/pilot-0.json")
    assert "No follow-up recorded" in notes.read_text()


@pytest.mark.asyncio
async def test_exact_decimal_budget_and_invalid_limits(tmp_path, packet):
    packet["intake"]["protect"] = {"latency": {"direction": "lower", "max_regression": 0.1}}
    pair = packet["compare"]["pairs"][0]
    pair["stock"]["metrics"]["latency"] = 0.3
    pair["patched"]["metrics"]["latency"] = 0.4
    assert (await check(tmp_path, packet))["decision"] == "accept"
    packet["intake"]["protect"]["latency"]["max_regression"] = -0.1
    with pytest.raises(ValueError, match="max_regression"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_derived_note_cannot_overwrite_frozen_evidence(tmp_path, packet):
    notes = tmp_path / "NEXT_STEPS.md"
    notes.write_text("Prior evidence")
    packet["intake"]["evidence"].append(notes.name)
    with pytest.raises(ValueError, match="reserved"):
        await execute(tmp_path, packet, [], repairs=0)
    assert notes.read_text() == "Prior evidence"


@pytest.mark.asyncio
@pytest.mark.parametrize("objective_reduction", ["mean", "median"])
@pytest.mark.parametrize("direction,breach", [("lower", 9000), ("higher", 0)])
async def test_limit_defaults_to_worst_pair_in_both_directions(
    tmp_path, packet, objective_reduction, direction, breach
):
    limit = {"direction": direction, "max_regression": 64}
    packet["intake"].update(aggregation=objective_reduction, protect={"budget": limit})
    pair = packet["compare"]["pairs"][0]
    for run in pair.values():
        run["metrics"]["budget"] = 1000
    add_pair(packet, "b", 9)
    tail = add_pair(packet, "c", 9)
    tail["patched"]["metrics"]["budget"] = breach
    with pytest.raises(ValueError, match="budget: agreed regression limit"):
        await check(tmp_path, packet)
    limit["aggregation"] = "median"
    assert (await check(tmp_path, packet))["decision"] == "accept"
    limit["aggregation"] = "mean"
    with pytest.raises(ValueError, match="budget: agreed regression limit"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_idle_wins_cannot_hide_loss_on_exercised_subset(tmp_path, packet):
    packet["compare"]["pairs"][0]["patched"]["metrics"]["ttft"] = 11
    for name in ("b", "c"):
        pair = add_pair(packet, name, 5)
        pair["patched"]["routes"]["op"].update(calls=0, hits=0, fallbacks={})
    with pytest.raises(ValueError, match="no observed improvement"):
        await check(tmp_path, packet)


@pytest.mark.asyncio
async def test_missing_report_goes_to_repair_before_review(tmp_path, packet):
    report = tmp_path / "REPORT.md"
    events = []

    def omit_then_restore(phase, _):
        if phase == "compare":
            if report.exists():
                report.unlink()
            else:
                report.write_text("Recovered report")

    result = await execute(tmp_path, packet, ["pass"] * 3, change=omit_then_restore, record=events)
    assert "compare: accept" in result
    assert events[-3:] == ["write:compare", "write:compare", "review:compare"]
    initial = json.loads((tmp_path / "k2e-review/compare-0.json").read_text())
    assert initial["decision"] == "fix" and "REPORT.md" in initial["evidence"]


@pytest.mark.asyncio
async def test_blocked_rerun_retires_old_advice(tmp_path, packet):
    packet["compare"]["followups"] = [{"idea": "Try fusion", "evidence": "speed.log", "check": "Time it"}]
    await execute(tmp_path, packet, ["pass"] * 3)
    original = (tmp_path / "NEXT_STEPS.md").read_bytes()
    packet["compare"]["followups"] = []
    with pytest.raises(ValueError, match="blocked"):
        await execute(tmp_path, packet, ["blocked"], after_review="k2e-review/pilot-0.json")
    assert not (tmp_path / "NEXT_STEPS.md").exists()
    assert (tmp_path / "k2e-review/compare-0-next.md").read_bytes() == original


@pytest.mark.asyncio
async def test_pilot_reports_an_ineligible_key_and_missing_candidate(tmp_path, packet):
    packet["intake"]["excluded"] = {"unsafe": "unsafe"}
    packet["pilot"].update(ready={}, excluded={"unsafe": "already excluded"})
    with pytest.raises(ValueError, match=r"missing=\['op'\], extra=\['unsafe'\]"):
        await check(tmp_path, packet)
