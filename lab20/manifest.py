"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from decimal import Decimal, ROUND_CEILING
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import (_checkout_stable_sha256, check_lockfile, sha256_file, tree_sha256,
                        verify_checksums, verify_harness_pin)

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    runs = sum(v["full_runs"] for v in sprint_plan["sprints"].values()) + sprint_plan["regression_runs"]
    raw = Decimal(str(round(float(full_run_cost_usd), 6))) * runs * (Decimal(1) + Decimal(str(sprint_plan["safety_margin"])))
    return float((raw * 100).to_integral_value(rounding=ROUND_CEILING) / 100)


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    pin_status = tree_sha256(BENCH_DIR)
    if pin_status != pin["tree_sha256"]:
        raise ValueError("benchmark tree does not match its pin")
    sums = verify_checksums(SLICES / "SHA256SUMS")
    task_file = SLICES / "retail_dev_task_ids.json"
    if not sums.get(task_file.name, False):
        raise ValueError("original task-id file does not match SHA256SUMS")
    lock = check_lockfile(ROOT / "requirements.lock")
    if not lock["ok"]:
        raise ValueError("requirements.lock does not match installed packages: " + "; ".join(lock["mismatches"]))
    harness_state = harness_commit_sha(HARNESS_DIR)
    release = verify_harness_pin(HARNESS_DIR)
    prompt_rel = registry["harnesses"][harness]["system_prompt"]
    prompt_hash = _checkout_stable_sha256(ROOT / prompt_rel)
    ids_data = json.loads(task_file.read_text(encoding="utf-8"))
    ids = ids_data["task_ids"] if isinstance(ids_data, dict) else ids_data
    sums_digest = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    if frozen_at is None:
        frozen_at = datetime.now(ICT).isoformat(timespec="seconds")
    frozen = datetime.fromisoformat(frozen_at)
    if frozen.tzinfo is None:
        raise ValueError("frozen_at must include a timezone offset")
    model_entry = registry["targets"][model]
    sim_entry = registry["simulators"][simulator]
    guard_hash = _checkout_stable_sha256(ROOT / "requirements.lock")
    cap = compute_budget_cap(econ["full_run_cost_usd"], load_yaml(CONFIG / "sprint_plan.yaml"))
    m = {
        "team_name": team_name,
        "frozen_at": frozen_at,
        "benchmark": {"name": "tau2-bench-retail", "repo_commit_sha": pin["commit_sha"],
                      "task_ids_sha256": sums_digest, "total_tasks": len(ids),
                      "evaluated_tasks": baseline["reliability"]["N_tasks"],
                      "audit_exclusions": exclusions},
        "harness": {"git_commit_sha": harness_state["sha"], "sha_source": harness_state["source"],
                    "dirty": harness_state["dirty"], "release_sha": release["release_sha"],
                    "release_tree_match": release["ok"], "system_prompt_sha256": prompt_hash},
        "models": {"target_model": model_entry["snapshot"], "target_params": model_entry["params"],
                   "user_simulator": sim_entry["snapshot"], "simulator_params": sim_entry["params"]},
        "protocol": {"k": k, "n_trials": n_trials, "max_turns": guard["max_turns"],
                     "hard_budget_cap_usd_n21_n23": cap},
        "baseline_metrics": {"pass_1": round(rel["pass_1"], 4), "pass_k": round(rel["pass_k"], 4),
                             "ci_95_pass_k": [round(v, 4) for v in rel["pass_k_bootstrap_ci"]],
                             "cost_per_solved_task_usd": round(econ["cost_per_solved_task_usd"], 4),
                             "latency_per_solved_task_sec": round(econ["latency_per_solved_task_sec"], 2),
                             "p95_latency_sec": round(econ["p95_latency_sec"], 2),
                             "eval_overhead_usd": round(econ["eval_overhead_usd"], 4)},
        "environment": {"python": sys.version.split()[0], "requirements_lock_sha256": guard_hash,
                        "installed_packages": lock["packages"]},
    }
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    return m


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    problems = []
    def mapping(obj, key, name):
        value = obj.get(key) if isinstance(obj, dict) else None
        if not isinstance(value, dict):
            problems.append(f"{name} must be a mapping")
            return {}
        return value
    if not isinstance(m, dict):
        return ["manifest must be a mapping"]
    if not isinstance(m.get("team_name"), str) or not m["team_name"].strip() or any(c in m["team_name"] for c in "<>"):
        problems.append("team_name is missing or a template placeholder")
    try:
        stamp = datetime.fromisoformat(m.get("frozen_at", "").replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError
    except (TypeError, ValueError):
        problems.append("frozen_at must be ISO-8601 with timezone offset")
    bench, harness = mapping(m, "benchmark", "benchmark"), mapping(m, "harness", "harness")
    models, protocol = mapping(m, "models", "models"), mapping(m, "protocol", "protocol")
    baseline = mapping(m, "baseline_metrics", "baseline_metrics")
    if not isinstance(bench.get("repo_commit_sha"), str) or not SHA1_RE.fullmatch(bench.get("repo_commit_sha", "")):
        problems.append("benchmark.repo_commit_sha must be 40 lowercase hex")
    if not isinstance(harness.get("git_commit_sha"), str) or not SHA1_RE.fullmatch(harness.get("git_commit_sha", "")):
        problems.append("harness.git_commit_sha must be 40 lowercase hex")
    for name, value in (("benchmark.task_ids_sha256", bench.get("task_ids_sha256")),
                        ("harness.system_prompt_sha256", harness.get("system_prompt_sha256"))):
        if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
            problems.append(f"{name} must be 64 lowercase hex")
    for key in ("target_model", "user_simulator"):
        value = models.get(key)
        if not isinstance(value, str) or not value.strip() or any(x in value.lower() for x in ("latest", "preview")):
            problems.append(f"models.{key} is missing or moving")
    k, n, cap = protocol.get("k"), protocol.get("n_trials"), protocol.get("hard_budget_cap_usd_n21_n23")
    if not isinstance(k, int) or isinstance(k, bool) or not isinstance(n, int) or isinstance(n, bool) or not 1 <= k <= n:
        problems.append("protocol requires integer 1 <= k <= n_trials")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap <= 0:
        problems.append("protocol hard budget cap must be positive")
    for key in ("pass_1", "pass_k"):
        val = baseline.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not 0 <= val <= 1:
            problems.append(f"baseline_metrics.{key} must be in [0,1]")
    ci = baseline.get("ci_95_pass_k")
    if (not isinstance(ci, list) or len(ci) != 2 or any(not isinstance(x, (int, float)) for x in ci)
            or ci[0] > ci[1] or not isinstance(baseline.get("pass_k"), (int, float))
            or not ci[0] <= baseline["pass_k"] <= ci[1]):
        problems.append("baseline_metrics.ci_95_pass_k must enclose pass_k")
    for key in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec", "eval_overhead_usd"):
        val = baseline.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val < 0:
            problems.append(f"baseline_metrics.{key} must be finite and nonnegative")
    exclusions = bench.get("audit_exclusions", [])
    if not isinstance(exclusions, list) or any(not isinstance(e, dict) or not e.get("id") or
            e.get("reason") not in {"Ambiguous-Instruction", "Checker-Bug"} for e in exclusions):
        problems.append("benchmark.audit_exclusions contains an invalid entry")
    if harness.get("dirty") is True:
        problems.append("harness is dirty")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
