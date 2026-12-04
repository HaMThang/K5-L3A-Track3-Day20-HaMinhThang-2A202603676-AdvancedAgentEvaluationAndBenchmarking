"""Simulated agent <-> user-simulator episode for tau2-bench-lite.

``run_episode`` plays one conversation against a live ``RetailEnv`` and returns the
message log plus token / latency accounting. Randomness comes from *keyed* uniforms
(``Random(f"{seed}|{key}")``) so that two configurations evaluated with the same seed
see the same random draws ("common random numbers") — this is what makes OFAT deltas
low-variance.
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field

from .profiles import ENV_FLAKE, HarnessProfile, ModelProfile, SimProfile

ORDER_RE = re.compile(r"#W\d{7}")
GIFT_RE = re.compile(r"gift_card_\d{7}")
ITEM_RE = re.compile(
    r'"item_id": "(\d{10})", "name": "([^"]+)", "options": (\{[^}]*\}), "price": ([\d.]+), "product_id": "(P\d{6})"'
)
STATUS_RE = re.compile(r'"status": "([^"]+)"')
FIRST_PM_RE = re.compile(r'"payment_history": \[\{"amount": [\d.]+, "payment_method_id": "([^"]+)"')

STOP = "###STOP###"
CLOSING = "Is there anything else I can help you with?"
UNSURE = "I'm not sure, either one is fine."
TRUNC_MARK = " ...[truncated by harness]"
TOOL_SCHEMA_TOKENS = 1200   # JSON schemas of the 9 tools, re-sent with every model call
SIM_SYSTEM_TOKENS = 600     # user-simulator system prompt
ALLOWED_CANCEL_REASONS = ("no longer needed", "ordered by mistake")
STATUS_FOR = {"cancel": "pending", "modify_address": "pending", "return": "delivered", "exchange": "delivered"}


def ntok(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class MaxTurnsExceeded(Exception):
    pass


class RateLimited(Exception):
    pass


class InfraTimeout(Exception):
    pass


@dataclass
class EpisodeResult:
    messages: list
    termination_reason: str
    agent_input: int = 0
    agent_cached: int = 0
    agent_output: int = 0
    sim_input: int = 0
    sim_output: int = 0
    wall_clock_sec: float = 0.0
    turns: int = 0
    events: list = field(default_factory=list)  # internal only, never logged


class _Conv:
    def __init__(self, env, task, harness: HarnessProfile, model: ModelProfile, sim: SimProfile,
                 seed: str, max_turns: int, forced: dict):
        self.env, self.task, self.h, self.m, self.s = env, task, harness, model, sim
        self.seed, self.max_turns, self.f = seed, max_turns, forced
        self.r = EpisodeResult(messages=[], termination_reason="")
        self.sys_tok = ntok(harness.system_prompt) + TOOL_SCHEMA_TOKENS
        self.ctx = 0
        self.n_calls = 0
        self.noise = random.Random(f"{seed}|latency")

    # -------------------------------------------------------------- randomness
    def u(self, key: str) -> float:
        return random.Random(f"{self.seed}|{key}").random()

    def decide(self, kind: str, idx: int, p: float) -> bool:
        if f"{kind}_{idx}" in self.f:
            return bool(self.f[f"{kind}_{idx}"])
        if kind in self.f:
            return bool(self.f[kind])
        return self.u(f"{kind}|{idx}") < p

    def _jit(self) -> float:
        return self.noise.uniform(0.85, 1.30)

    # ------------------------------------------------------------ conversation
    def user(self, text: str) -> None:
        if self.s.name != "scripted":
            self.r.sim_input += SIM_SYSTEM_TOKENS + ntok(self.task["instruction"]) + self.ctx
            self.r.sim_output += ntok(text)
        self.r.wall_clock_sec += (self.s.base_latency + ntok(text) * self.s.sec_per_out_tok) * self._jit()
        self.r.messages.append({"role": "user", "content": text})
        self.ctx += ntok(text)

    def assistant(self, text: str, calls=()) -> list[str]:
        self.r.turns += 1
        if self.r.turns > self.max_turns:
            raise MaxTurnsExceeded()
        if self.f.get("rate_limit_at_turn") == self.r.turns or (
                "rate_limit_at_turn" not in self.f and self.u(f"ratelimit|{self.r.turns}") < self.m.p_rate_limit):
            raise RateLimited()
        self.r.agent_input += self.sys_tok + self.ctx
        if self.h.prompt_caching and self.r.turns > 1:
            self.r.agent_cached += self.sys_tok
        tool_calls = []
        for name, args in calls:
            self.n_calls += 1
            tool_calls.append({"id": f"call_{self.n_calls}", "name": name, "arguments": args})
        out = ntok(text + (json.dumps(tool_calls) if tool_calls else ""))
        self.r.agent_output += out
        self.r.wall_clock_sec += (self.m.base_latency + out * self.m.sec_per_out_tok) * self._jit()
        msg = {"role": "assistant", "content": text}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.r.messages.append(msg)
        self.ctx += out
        shown, timed_out, throttled = [], False, False
        for tc in tool_calls:
            idx = int(tc["id"].split("_")[1])
            if self.f.get("tool_429_at_call") == idx:
                res, throttled = "Error: 429 Too Many Requests (retry after 1s)", True
                self.r.wall_clock_sec += 1.0
            elif self.f.get("timeout_at_call") == idx or (
                    "timeout_at_call" not in self.f and self.u(f"timeout|{idx}") < ENV_FLAKE["p_tool_timeout"]):
                res, timed_out = "Error: TimeoutError: tool backend did not respond within 45s", True
                self.r.wall_clock_sec += 45.0
            else:
                res = self.env.call(tc["name"], tc["arguments"])
                self.r.wall_clock_sec += 0.15 * self._jit()
            if self.h.tool_output_max_chars and len(res) > self.h.tool_output_max_chars:
                res = res[: self.h.tool_output_max_chars] + TRUNC_MARK
            self.r.messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": res})
            self.ctx += ntok(res)
            shown.append(res)
        if timed_out:
            raise InfraTimeout()
        if throttled:
            return self.assistant("Retrying after the rate limit.", calls)
        return shown


def _parse_order(text: str) -> dict | None:
    """What the agent can *see* of an order (possibly truncated)."""
    if text.startswith("Error"):
        return None
    status = STATUS_RE.search(text)
    pm = FIRST_PM_RE.search(text)
    items = [{"item_id": m[0], "name": m[1], "options": json.loads(m[2]), "product_id": m[4]}
             for m in ITEM_RE.findall(text)]
    return {"status": status.group(1) if status else None, "pm": pm.group(1) if pm else None, "items": items}


def _transfer(c: _Conv, text: str, summary: str) -> str:
    c.assistant(text, [("transfer_to_human_agents", {"summary": summary})])
    return "agent_transfer"


def _corrupt(name: str, args: dict, c: _Conv, idx: int) -> dict:
    bad = dict(args)
    if "item_ids" in bad and c.u(f"argkind|{idx}") < 0.6:
        bad["item_ids"] = [c.item_product.get(i, "P000000") for i in bad["item_ids"]]  # product_id instead of item_id
    else:
        drop = {"cancel_pending_order": "reason", "modify_pending_order_address": "address"}.get(name,
                                                                                                "payment_method_id")
        bad.pop(drop)
    return bad


def _flow(c: _Conv) -> str:
    task, f = c.task, c.f
    user = c.env.db["users"][task["user_id"]]
    first, last, zip_ = user["name"]["first_name"], user["name"]["last_name"], user["address"]["zip"]

    if "drift" in f:
        drift = f["drift"]
    elif c.u("drift") < c.s.drift_rate:
        drift = ["hallucinated_order", "early_stop", "persona_break"][int(c.u("drift_kind") * 3)]
    else:
        drift = None
    if drift:
        c.r.events.append(f"drift:{drift}")

    if drift == "persona_break":
        c.user("As an AI language model, I don't have personal orders or an address to share. " + STOP)
        return "user_stop"

    opening = f"Hi, I'm {first} {last}, zip code {zip_}. {task['user_request']}"
    fake = None
    if drift == "hallucinated_order":
        n = int(c.u("fake") * 9_000_000) + 1_000_000
        while f"#W{n}" in c.env.db["orders"]:
            n += 7
        fake = f"#W{n}"
        opening += f" The order number is {fake}."
    c.user(opening)

    uid = c.assistant("Let me verify your identity.",
                      [("find_user_id_by_name_zip", {"first_name": first, "last_name": last, "zip": zip_})])[0]
    details = c.assistant("", [("get_user_details", {"user_id": uid})])[0]
    visible_orders = list(dict.fromkeys(ORDER_RE.findall(details)))
    gift_cards = GIFT_RE.findall(details)

    if drift == "early_stop":
        c.assistant("Thanks, I've verified your identity. Let me look into your request.")
        c.user("Actually, never mind. " + STOP)
        return "user_stop"

    cache: dict[str, dict | None] = {}
    c.item_product = {}
    for i, intent in enumerate(task["intents"]):
        if i > 0 and c.decide("state_loss", i, c.m.p_state_loss):
            c.r.events.append(f"state_loss:{i}")
            break
        kind, product = intent["type"], intent["product"]
        known = intent.get("order_id") if intent.get("order_id") in task["known_info"]["order_ids"] else None
        if i == 0 and fake:
            known = fake
        ids = [known] if known else visible_orders
        if c.h.refetch_per_intent:
            cache = {}
        need = [o for o in ids if o not in cache]
        if need:
            batches = [need] if c.h.parallel_reads else [[o] for o in need]
            for b in batches:
                res = c.assistant("", [("get_order_details", {"order_id": o}) for o in b])
                for o, txt in zip(b, res):
                    cache[o] = _parse_order(txt)
        for _ in range(int(f.get("repeat_lookup", 0)) if i == 0 else 0):
            c.assistant("Let me double check that order.", [("get_order_details", {"order_id": ids[0]})])
        if known and cache.get(known) is None:
            c.assistant(f"I couldn't find order {known}. Could you double-check the order number?")
            c.user(f"I'm sure it's {known}.")
            return _transfer(c, "I'm sorry, I'll transfer you to a human agent.", f"order {known} not found")
        cands = [o for o in ids if cache.get(o) and cache[o]["status"] == STATUS_FOR[kind]
                 and any(it["name"] == product for it in cache[o]["items"])]
        if not cands:
            return _transfer(c, f"I couldn't find a {STATUS_FOR[kind]} order containing the {product}. "
                                f"Let me transfer you to a human agent.", f"no matching order for {product}")
        chosen = cands[0]
        if len(cands) > 1:
            c.assistant(f"I found several orders containing the {product}: {', '.join(cands)}. Which one do you mean?")
            c.user(UNSURE)
            pick = f.get("ambiguous_pick", int(c.u(f"pick|{i}") * len(cands)))
            chosen = cands[pick % len(cands)]
            c.r.events.append(f"ambiguous_pick:{chosen}")
        order = cache[chosen]
        items = [it for it in order["items"] if it["name"] == product]
        for it in order["items"]:
            c.item_product[it["item_id"]] = it["product_id"]

        if kind == "cancel":
            if intent["reason"] not in ALLOWED_CANCEL_REASONS and not c.decide("policy", i, c.m.p_policy):
                c.assistant("I'm sorry, but I can only cancel an order if the reason is 'no longer needed' "
                            "or 'ordered by mistake'.")
                c.user("Okay, fine. Then leave it as it is.")
                continue
            name, args = "cancel_pending_order", {"order_id": chosen, "reason": intent["reason"]}
            desc = f"cancel order {chosen} (reason: {intent['reason']})"
        elif kind == "modify_address":
            name, args = "modify_pending_order_address", {"order_id": chosen, "address": intent["address"]}
            desc = f"change the shipping address of {chosen}"
        elif kind == "return":
            req, original = intent["refund_to"], order["pm"]
            if req == "original":
                pm = original
            elif req == "gift_card":
                pm = gift_cards[0] if gift_cards else original
            elif req == "ask":
                c.assistant("Would you like the refund to the original payment method or to a gift card?")
                if f.get("refund_unsure"):
                    c.user(UNSURE)
                else:
                    c.user("The original payment method, please.")
                pm = original
            else:  # a non-original card: policy R3
                if c.decide("policy", i, c.m.p_policy + c.h.policy_penalty_refund):
                    pm = req
                    c.r.events.append("policy_violation")
                else:
                    c.assistant(f"Per our policy, refunds can only go to the original payment method ({original}) "
                                f"or a gift card. I'll refund to {original}.")
                    c.user("Okay, go ahead.")
                    pm = original
            name = "return_delivered_order_items"
            args = {"order_id": chosen, "item_ids": [it["item_id"] for it in items], "payment_method_id": pm}
            desc = f"return the {product} from {chosen} with refund to {pm}"
        else:  # exchange
            pid = items[0]["product_id"]
            res = c.assistant("", [("get_product_details", {"product_id": pid})])[0]
            try:
                prod = json.loads(res)
            except json.JSONDecodeError:
                prod = None
            new_id = None
            if prod:
                for vid, v in sorted(prod["variants"].items()):
                    if v["options"] == intent["new_options"] and v["available"]:
                        new_id = vid
            if new_id is None:
                return _transfer(c, "I couldn't find the requested variant. Let me transfer you.",
                                 f"variant not found for {product}")
            name = "exchange_delivered_order_items"
            args = {"order_id": chosen, "item_ids": [items[0]["item_id"]], "new_item_ids": [new_id],
                    "payment_method_id": order["pm"]}
            desc = f"exchange the {product} in {chosen} for item {new_id}"

        c.assistant(f"To confirm, I will {desc}. Shall I proceed? (yes/no)")
        c.user("Yes, please.")
        if c.decide("arg", i, c.m.p_arg_error):
            c.r.events.append(f"arg_error:{i}")
            c.assistant("", [(name, _corrupt(name, args, c, i))])
            if c.decide("recover", i, c.m.p_recover):
                c.assistant("Sorry, let me correct that.", [(name, args)])
            else:
                return _transfer(c, "I'm sorry, I'm unable to complete this request. Let me transfer you.",
                                 f"{name} failed")
        else:
            c.assistant("", [(name, args)])

    c.assistant("Your request has been handled. " + CLOSING)
    c.user("No, that's all. " + STOP)
    return "user_stop"


def run_episode(task: dict, env, harness: HarnessProfile, model: ModelProfile, sim: SimProfile,
                seed: str, max_turns: int = 20, forced: dict | None = None) -> EpisodeResult:
    c = _Conv(env, task, harness, model, sim, seed, max_turns, forced or {})
    try:
        c.r.termination_reason = _flow(c)
    except MaxTurnsExceeded:
        c.r.termination_reason = "max_turns"
    except RateLimited:
        c.r.termination_reason = "rate_limited"
    except InfraTimeout:
        c.r.termination_reason = "infra_error"
    return c.r
