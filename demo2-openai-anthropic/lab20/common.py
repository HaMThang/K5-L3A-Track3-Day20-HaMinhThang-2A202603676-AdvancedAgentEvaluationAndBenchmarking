"""Shared helpers (provided — no TODOs here)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RUNS = ROOT / "runs"
SLICES = ROOT / "slices"
CONFIG = ROOT / "config"
CALIBRATION = ROOT / "calibration"
BENCH_DIR = ROOT / "benchmarks" / "tau2_bench_lite"
HARNESS_DIR = ROOT / "agent_harness"

AUDIT_LABELS = ["Valid", "Ambiguous-Instruction", "Checker-Bug", "Simulator-Drift", "Env-Flake"]
FAILURE_BUCKETS = [
    "Policy / Reasoning Violation",
    "Tool Schema / Arg Error",
    "Context / State Tracking Loss",
    "Simulator / Ambiguity Breakdown",
    "Harness / Infra Error",
]
OTHER_BUCKET = "Other"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def user_messages(traj: dict) -> list[str]:
    return [m["content"] for m in traj["messages"] if m["role"] == "user"]


def tool_messages(traj: dict) -> list[dict]:
    return [m for m in traj["messages"] if m["role"] == "tool"]


def tool_calls_with_results(traj: dict) -> list[tuple[dict, str]]:
    """[(tool_call, logged_result_content), ...] in conversation order."""
    results = {m["tool_call_id"]: m["content"] for m in traj["messages"] if m["role"] == "tool"}
    out = []
    for m in traj["messages"]:
        if m["role"] == "assistant":
            for tc in m.get("tool_calls", []):
                out.append((tc, results.get(tc["id"], "")))
    return out
