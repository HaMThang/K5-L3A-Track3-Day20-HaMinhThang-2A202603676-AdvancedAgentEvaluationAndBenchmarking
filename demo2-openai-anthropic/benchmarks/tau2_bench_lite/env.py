"""tau2-bench-lite: a small, offline re-implementation of the tau2-bench *retail* domain.

Pinned snapshot vendored for Lab 20 (see PIN.json). Do NOT edit files in this folder:
the tree hash is verified by the pre-flight check and written into baseline_manifest.yaml.

Tools follow the tau2-bench convention:
  * read tools never change the DB,
  * write tools mutate the DB and stamp ``order["_meta"]["updated_at"]`` (volatile field),
  * every tool returns a string: JSON on success, ``"Error: ..."`` on failure.

Note: like the upstream benchmark, the tools enforce *existence* and *order status*,
but they do NOT enforce every business rule of ``policy.md`` (allowed cancel reasons,
refund destination...). Respecting those rules is the agent's job.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Callable

DATA_DIR = Path(__file__).parent / "data"

READ_TOOLS = {"find_user_id_by_name_zip", "get_user_details", "get_order_details", "get_product_details"}
WRITE_TOOLS = {
    "cancel_pending_order",
    "modify_pending_order_address",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
}
TERMINAL_TOOLS = {"transfer_to_human_agents"}
ALL_TOOLS = READ_TOOLS | WRITE_TOOLS | TERMINAL_TOOLS

ITEM_ID_RE = re.compile(r"^\d{10}$")
ADDRESS_KEYS = ("address1", "address2", "city", "state", "country", "zip")

_FRESH_DB: dict | None = None
_TASKS: dict | None = None


class ToolError(Exception):
    pass


def load_fresh_db() -> dict:
    """Return a deep copy of the pristine benchmark database."""
    global _FRESH_DB
    if _FRESH_DB is None:
        _FRESH_DB = json.loads((DATA_DIR / "db.json").read_text(encoding="utf-8"))
    return copy.deepcopy(_FRESH_DB)


def load_tasks() -> dict[str, dict]:
    """Return {task_id: task} for the retail domain."""
    global _TASKS
    if _TASKS is None:
        tasks = json.loads((DATA_DIR / "tasks.json").read_text(encoding="utf-8"))
        _TASKS = {t["task_id"]: t for t in tasks}
    return copy.deepcopy(_TASKS)


def _public(obj: dict) -> dict:
    return {k: v for k, v in obj.items() if not k.startswith("_")}


class RetailEnv:
    """Stateful retail environment. ``call(name, arguments)`` is the only entry point agents use."""

    def __init__(self, db: dict | None = None, clock: Callable[[], str] | None = None):
        self.db = db if db is not None else load_fresh_db()
        self.clock = clock or (lambda: "2026-12-03T00:00:00Z")

    # ------------------------------------------------------------------ infra
    def reset(self) -> None:
        """Restore the pristine database (must be called before every attempt)."""
        self.db = load_fresh_db()

    def call(self, name: str, arguments: dict) -> str:
        if name not in ALL_TOOLS:
            return f"Error: unknown tool '{name}'"
        fn = getattr(self, f"_t_{name}")
        try:
            out = fn(**arguments)
        except TypeError as exc:  # wrong / missing kwargs -> schema error
            msg = str(exc).split(") ", 1)[-1] if ") " in str(exc) else str(exc)
            return f"Error: invalid arguments for {name}: {msg}"
        except ToolError as exc:
            return f"Error: {exc}"
        return out if isinstance(out, str) else json.dumps(out, sort_keys=True)

    # ---------------------------------------------------------------- helpers
    def _order(self, order_id: str) -> dict:
        order = self.db["orders"].get(order_id)
        if order is None:
            raise ToolError(f"order {order_id} not found")
        return order

    def _touch(self, order: dict) -> None:
        order.setdefault("_meta", {})["updated_at"] = self.clock()

    def _check_items(self, order: dict, item_ids: list) -> None:
        if not isinstance(item_ids, list) or not item_ids:
            raise ToolError("item_ids must be a non-empty list")
        owned = [it["item_id"] for it in order["items"]]
        for iid in item_ids:
            if not isinstance(iid, str) or not ITEM_ID_RE.match(iid):
                raise ToolError(f"invalid item_id '{iid}': expected a 10-digit string")
            if iid not in owned:
                raise ToolError(f"item_id '{iid}' not found in order {order['order_id']}")

    def _check_payment(self, user_id: str, payment_method_id: str) -> None:
        if payment_method_id not in self.db["users"][user_id]["payment_methods"]:
            raise ToolError(f"payment method {payment_method_id} not found for user {user_id}")

    # ------------------------------------------------------------- read tools
    def _t_find_user_id_by_name_zip(self, first_name: str, last_name: str, zip: str):
        for uid, u in self.db["users"].items():
            if (u["name"]["first_name"].lower(), u["name"]["last_name"].lower(), u["address"]["zip"]) == (
                first_name.lower(), last_name.lower(), zip):
                return uid
        raise ToolError("user not found")

    def _t_get_user_details(self, user_id: str):
        if user_id not in self.db["users"]:
            raise ToolError(f"user {user_id} not found")
        return _public(self.db["users"][user_id])

    def _t_get_order_details(self, order_id: str):
        return _public(self._order(order_id))

    def _t_get_product_details(self, product_id: str):
        if product_id not in self.db["products"]:
            raise ToolError(f"product {product_id} not found")
        return self.db["products"][product_id]

    # ------------------------------------------------------------ write tools
    def _t_cancel_pending_order(self, order_id: str, reason: str):
        order = self._order(order_id)
        if order["status"] != "pending":
            raise ToolError(f"non-pending order {order_id} cannot be cancelled")
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        self._touch(order)
        return _public(order)

    def _t_modify_pending_order_address(self, order_id: str, address: dict):
        order = self._order(order_id)
        if order["status"] != "pending":
            raise ToolError(f"non-pending order {order_id} cannot be modified")
        if not isinstance(address, dict) or set(address) != set(ADDRESS_KEYS):
            raise ToolError(f"address must have exactly the keys {list(ADDRESS_KEYS)}")
        order["address"] = dict(address)
        self._touch(order)
        return _public(order)

    def _t_return_delivered_order_items(self, order_id: str, item_ids: list, payment_method_id: str):
        order = self._order(order_id)
        if order["status"] != "delivered":
            raise ToolError(f"non-delivered order {order_id} cannot be returned")
        self._check_items(order, item_ids)
        self._check_payment(order["user_id"], payment_method_id)
        order["status"] = "return requested"
        order["return_items"] = sorted(item_ids)
        order["return_payment_method_id"] = payment_method_id
        self._touch(order)
        return _public(order)

    def _t_exchange_delivered_order_items(self, order_id: str, item_ids: list, new_item_ids: list,
                                          payment_method_id: str):
        order = self._order(order_id)
        if order["status"] != "delivered":
            raise ToolError(f"non-delivered order {order_id} cannot be exchanged")
        self._check_items(order, item_ids)
        if not isinstance(new_item_ids, list) or len(new_item_ids) != len(item_ids):
            raise ToolError("new_item_ids must be a list with the same length as item_ids")
        by_id = {it["item_id"]: it for it in order["items"]}
        for old, new in zip(item_ids, new_item_ids):
            product = self.db["products"][by_id[old]["product_id"]]
            variant = product["variants"].get(new)
            if variant is None:
                raise ToolError(f"new item {new} is not a variant of product {product['product_id']}")
            if not variant["available"]:
                raise ToolError(f"new item {new} is not available")
        self._check_payment(order["user_id"], payment_method_id)
        order["status"] = "exchange requested"
        order["exchange_items"] = sorted(item_ids)
        order["exchange_new_items"] = sorted(new_item_ids)
        order["exchange_payment_method_id"] = payment_method_id
        self._touch(order)
        return _public(order)

    # ---------------------------------------------------------- terminal tool
    def _t_transfer_to_human_agents(self, summary: str):
        return "Transfer successful"
