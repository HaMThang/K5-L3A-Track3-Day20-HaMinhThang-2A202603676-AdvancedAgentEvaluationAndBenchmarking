"""Checkers for tau2-bench-lite.

* ``end_state_hash`` / ``evaluate``  -> the *strict* end-state DB hashing used since v0.3.0.
  Every non-volatile field of the DB is hashed; keys starting with ``_`` (e.g. ``_meta``
  timestamps) are volatile and ignored.
* ``legacy_projection_hash`` -> the old v0.2.x checker. It only hashed ``{order_id: status}``.
  The calibration slice handed out in Lab 20 was scored with THIS legacy checker.
"""
from __future__ import annotations

import hashlib
import json

from .env import RetailEnv, load_fresh_db


def _strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def end_state_hash(db: dict) -> str:
    """Strict hash of the whole DB, volatile keys excluded."""
    return _sha(_strip_volatile(db))


def fresh_db_hash() -> str:
    return end_state_hash(load_fresh_db())


def golden_final_db(task: dict) -> dict:
    """Replay the task's golden actions on a fresh DB and return the resulting DB."""
    env = RetailEnv()
    for action in task["golden_actions"]:
        result = env.call(action["name"], action["arguments"])
        if result.startswith("Error"):
            raise RuntimeError(f"golden action failed for {task['task_id']}: {result}")
    return env.db


def evaluate(task: dict, final_db: dict) -> int:
    """Strict checker: 1 iff the end state equals the golden end state."""
    return int(end_state_hash(final_db) == end_state_hash(golden_final_db(task)))


def legacy_projection_hash(db: dict) -> str:
    """v0.2.x checker (kept for reproducing old scores only)."""
    return _sha({oid: o["status"] for oid, o in db["orders"].items()})
