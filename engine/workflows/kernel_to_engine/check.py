# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the evidence for one integration campaign without loading any candidate code."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import statistics
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Count = Annotated[int, Field(ge=0)]
Digest = Annotated[str, StringConstraints(pattern="^[0-9a-f]{64}$")]
Direction = Literal["higher", "lower"]
NEXT_STEPS = "NEXT_STEPS.md"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Handoff(Record):
    summary: Name
    evidence: list[Name] = Field(min_length=1)


class Candidate(Record):
    submission: Name
    kernel: Name | None = None
    solution: Name
    files: list[Name] = Field(min_length=1)
    allow_fallback: list[Name] = []
    target: Name | None = Field(
        default=None, description="Optional model or endpoint. Omit for shared sites."
    )


class Limit(Record):
    direction: Direction
    max_regression: Annotated[
        FiniteFloat, Field(ge=0, description="Allowed worsening in the metric's own units")
    ]
    aggregation: Literal["worst", "median", "mean"] = Field(
        default="worst", description="Enforce each pair unless an aggregate budget was agreed at intake"
    )


class Intake(Handoff):
    ledger: Name | None
    objective: Name | None = Field(default=None, description="Omit with direction for correctness alone")
    direction: Direction | None = None
    aggregation: Literal["median", "mean"] = Field(
        default="median", description="Reduction of paired differences"
    )
    protect: dict[Name, Limit] | list[Name] = Field(
        default_factory=dict, description="Agreed limits, or names with criteria in the reviewed protocol"
    )
    candidates: dict[Name, Candidate]
    excluded: dict[Name, Name] = {}


class Route(Record):
    artifact: Digest
    calls: Count
    hits: Count
    fallbacks: dict[Name, Count]


class Probe(Route):
    correct: bool


class Pilot(Handoff):
    patch: Name | None
    context: Digest | None
    ready: dict[Name, Probe]
    excluded: dict[Name, Name]


class Run(Record):
    run: Name
    context: Digest
    workload: Digest
    requests: Annotated[int, Field(gt=0)]
    errors: Count
    metrics: dict[Name, FiniteFloat] = {}


class Stock(Run):
    candidate_hits: Count


class Patched(Run):
    patch_sha256: Digest
    routes: dict[Name, Route]


class Pair(Record):
    stock: Stock
    patched: Patched
    target: Name | None = Field(
        default=None, description="Limit route accounting to this target and shared sites"
    )


class FollowUp(Record):
    idea: Name
    evidence: Name = Field(description="One cited evidence path supporting the observation")
    check: Name = Field(description="Smallest future check that would distinguish the hypothesis")


class Comparison(Handoff):
    decision: Literal["verified", "accept", "reject", "inconclusive"]
    quality: Literal["pass", "fail", "unknown"]
    guards: Literal["pass", "fail", "unknown"] | None = None
    pairs: list[Pair]
    followups: list[FollowUp] = []


STAGES = {"intake": Intake, "pilot": Pilot, "compare": Comparison}


def require(valid, why):
    if not valid:
        raise ValueError(why)


def relative(name):
    p = PurePosixPath(name)
    require(
        p.parts
        and not p.is_absolute()
        and ".." not in p.parts
        and not name.startswith("~")
        and name == str(p),
        f"expected a relative workspace path: {name!r}",
    )
    return name


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON field")
    return obj


async def artifact_digest(read, solution, files):
    """Use KDA's artifact_digest convention, including the solution/ prefix."""
    digest = hashlib.sha256()
    folder = relative(solution)
    require(files and len(set(files)) == len(files), "empty or duplicate source paths")
    for name in sorted(files):
        content = await read(f"{folder}/{relative(name)}")
        digest.update(f"solution/{name}".encode() + b"\0" + content + b"\0")
    return digest.hexdigest()


def submissions(ledger):
    """Match the submitted code with a frozen trusted KDA ledger or its JSON export."""
    rows = (
        json.loads(ledger, object_pairs_hook=unique)
        if ledger.lstrip().startswith(b"[")
        else csv.DictReader(io.StringIO(ledger.decode()))
    )
    by_id = {}
    for row in rows:
        require(
            isinstance(row, dict)
            and isinstance(row.get("submission_id"), str)
            and row["submission_id"].strip(),
            "missing ledger submission ID",
        )
        key = row["submission_id"]
        require(key not in by_id, f"ambiguous submission: {key}")
        by_id[key] = row
    return by_id


def passed(row):
    return row.get("source") == "authoritative" and (
        row.get("correctness_passed") is True or row.get("correctness_passed") == "True"
    )


async def index(root, read, ledger, solutions):
    """Build the mechanical portion of INTAKE.json from a frozen delivery tree."""
    records = submissions(await read(relative(ledger)))
    candidates = {}
    unresolved = {}
    base = (root / relative(solutions)).resolve(strict=True)
    require(base.is_relative_to(root), "solutions outside workspace")
    for folder in sorted(base.iterdir()):
        if not folder.is_dir():
            continue
        code = folder / "solution"
        require(code.resolve().is_relative_to(root), "solution outside workspace")
        path = code.relative_to(root).as_posix()
        files = sorted(f.relative_to(code).as_posix() for f in code.rglob("*") if f.is_file())
        if not files:
            unresolved[folder.name] = "missing solution files"
            continue
        digest = await artifact_digest(read, path, files)
        matches = [
            i
            for i, row in records.items()
            if passed(row) and row.get("kernel") == folder.name and row.get("artifact_digest") == digest
        ]
        if len(matches) != 1:
            unresolved[folder.name] = f"{len(matches)} matching passing submissions"
            continue
        candidates[folder.name] = {"submission": matches[0], "solution": path, "files": files}
    require(candidates or unresolved, "no candidate directories found")
    return {"ledger": ledger, "candidates": candidates, "unresolved": unresolved}


async def approved(read, plan, ledger):
    by_id = submissions(ledger)
    artifacts = {}
    for name, candidate in plan.candidates.items():
        row = by_id.get(candidate.submission)
        require(row and row.get("kernel") == (candidate.kernel or name), f"{name}: no matching submission")
        require(
            passed(row),
            f"{name}: no passing authoritative result",
        )
        artifacts[name] = await artifact_digest(read, candidate.solution, candidate.files)
        require(artifacts[name] == row.get("artifact_digest"), f"{name}: source digest mismatch")
    return artifacts


def routing(plan, artifacts, routes):
    for name, route in routes.items():
        target = plan.candidates[name]
        require(route.artifact == artifacts[name], f"{name}: different artifact")
        require(route.calls == route.hits + sum(route.fallbacks.values()), f"{name}: unaccounted calls")
        unknown = {k for k, n in route.fallbacks.items() if n} - set(target.allow_fallback)
        require(not unknown, f"{name}: unexpected fallback reasons {sorted(unknown)}")


def improvement(pairs, metric, direction, aggregation):
    """Positive means better. Use the same units as the recorded metric."""
    reduce = {"worst": min, "median": statistics.median, "mean": statistics.mean}[aggregation]
    # Subtract the reported decimals so a change from 0.3 to 0.4 fits a 0.1 budget.
    deltas = (
        Decimal(str(pair.patched.metrics[metric])) - Decimal(str(pair.stock.metrics[metric]))
        for pair in pairs
    )
    return reduce(delta if direction == "higher" else -delta for delta in deltas)


def compare(plan, active, patch, context, results):
    """Check the frozen comparison. The reviewer assesses numerical evidence and uncertainty."""
    runs = set()
    hits = dict.fromkeys(active, 0)
    required = set(plan.protect)
    if plan.objective:
        required.add(plan.objective)
    exercised = []
    for pair in results.pairs:
        a, b = pair.stock, pair.patched
        for run in (a, b):
            require(run.run not in runs, f"reused run {run.run}")
            runs.add(run.run)
            require(run.errors == 0, f"{run.run}: failed requests in timing data")
            require(required <= run.metrics.keys(), f"{run.run}: missing metric")
        require(a.context == b.context == context, "different deployment contexts")
        require(a.workload == b.workload and a.requests == b.requests, "different request sets")
        require(a.candidate_hits == 0, f"{a.run}: candidate active in stock")
        require(b.patch_sha256 == patch, f"{b.run}: patch changed since pilot")
        sites = active.keys()
        if pair.target is not None:
            named = {k for k in active if plan.candidates[k].target == pair.target}
            require(named, f"{b.run}: unknown target {pair.target}")
            sites = named | {k for k in active if plan.candidates[k].target is None}
        require(b.routes.keys() == sites, f"{b.run}: bundle differs from pilot")
        routing(plan, active, b.routes)
        for name, route in b.routes.items():
            hits[name] += route.hits
        if any(r.hits for r in b.routes.values()):
            exercised.append(pair)
    if plan.protect:
        require(results.guards is not None, "missing guard assessment")
    if results.guards == "pass" and isinstance(plan.protect, dict):
        for metric, limit in plan.protect.items():
            require(results.pairs, f"{metric}: no measurements for guard")
            change = improvement(results.pairs, metric, limit.direction, limit.aggregation)
            require(
                change >= -Decimal(str(limit.max_regression)), f"{metric}: agreed regression limit exceeded"
            )
    if results.decision in {"verified", "accept"}:
        require(
            results.quality == "pass" and results.guards in (None, "pass"),
            "quality or protected metrics unverified",
        )
        require(all(hits.values()), "a candidate never ran in the measured bundle")
        if results.decision == "verified":
            require(plan.objective is None, "verified is for correctness-only checks")
        else:
            require(plan.objective, "accept requires a performance objective")
            require(
                improvement(results.pairs, plan.objective, plan.direction, plan.aggregation) > 0
                and improvement(exercised, plan.objective, plan.direction, plan.aggregation) > 0,
                "no observed improvement across matched pairs or on active traffic",
            )
    return hits


async def verify(read, through):
    """Return a digest of the handoffs and cited evidence, plus the reviewed scope."""
    fingerprint = hashlib.sha256()
    seen = set()

    async def include(path):
        require(path != NEXT_STEPS, f"{NEXT_STEPS} is reserved for the reviewed follow-up note")
        raw = await read(relative(path))
        require(raw.strip(), f"empty evidence: {path}")
        fingerprint.update(path.encode() + b"\0" + hashlib.sha256(raw).digest())
        return raw

    require(through in STAGES, "unknown stage")
    records = {}
    for phase, model in STAGES.items():
        raw = await include(f"{phase.upper()}.json")
        handoff = model.model_validate(json.loads(raw, object_pairs_hook=unique))
        for path in handoff.evidence:
            require(
                path not in {f"{p.upper()}.json" for p in STAGES} and not path.startswith("k2e-review/"),
                f"cite the underlying evidence: {path}",
            )
            if path not in seen:
                await include(path)
                seen.add(path)
        records[phase] = handoff
        if phase == through:
            break

    plan = records["intake"]
    require((plan.objective is None) == (plan.direction is None), "declare objective and direction together")
    require(plan.candidates or plan.excluded, "no candidates accounted for")
    require(plan.candidates.keys().isdisjoint(plan.excluded), "candidate also excluded")
    require(plan.ledger or not plan.candidates, "missing trusted submission ledger")
    active = await approved(read, plan, await include(plan.ledger)) if plan.candidates else {}
    patch = None
    if "pilot" in records:
        pilot = records["pilot"]
        reported = pilot.ready.keys() | pilot.excluded.keys()
        missing, extra = active.keys() - reported, reported - active.keys()
        require(
            active and not missing and not extra,
            f"pilot must account for every intake candidate, missing={sorted(missing)}, extra={sorted(extra)}",
        )
        require(pilot.ready.keys().isdisjoint(pilot.excluded), "ready candidate also excluded")
        if pilot.ready:
            require(pilot.patch and pilot.context, "missing engine patch or deployment context")
            patch = hashlib.sha256(await include(pilot.patch)).hexdigest()
        routing(plan, active, pilot.ready)
        require(all(r.correct for r in pilot.ready.values()), "failed correctness in pilot")
        require(all(r.hits for r in pilot.ready.values()), "pilot has a candidate with zero hits")
        active = {k: active[k] for k in pilot.ready}
    result = {"active": active, "patch_sha256": patch}
    if "compare" in records:
        require(active, "no candidates cleared the pilot")
        final = records["compare"]
        result["hits"] = compare(plan, active, patch, pilot.context, final)
        for step in final.followups:
            require(step.evidence in seen, f"uncited follow-up evidence: {step.evidence}")
        if final.followups:
            result["followups"] = [step.model_dump() for step in final.followups]
        await include("REPORT.md")
        result["decision"] = final.decision
    result["fingerprint"] = fingerprint.hexdigest()
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("through", choices=["index", *STAGES])
    cli.add_argument("--ledger", help="index only, relative path to trusted ledger CSV or JSON")
    cli.add_argument("--solutions", help="index only, root containing TASK/solution subdirectories")
    cli.add_argument("workspace", type=Path, nargs="?", default=Path.cwd())
    args = cli.parse_args()
    root = args.workspace.resolve()

    async def read(path):
        f = (root / path).resolve(strict=True)
        require(f.is_relative_to(root), f"path outside workspace: {path}")
        return f.read_bytes()

    try:
        if args.through == "index":
            require(args.ledger and args.solutions, "index needs --ledger and --solutions")
            result = index(root, read, args.ledger, args.solutions)
        else:
            require(not (args.ledger or args.solutions), "--ledger and --solutions apply only to index")
            result = verify(read, args.through)
        print(json.dumps(asyncio.run(result), sort_keys=True))
    except (ValueError, OSError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
