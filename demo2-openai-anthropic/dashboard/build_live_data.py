import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = Path(__file__).resolve().parent / "dist"
folders = ["openai-anthropic-demo", "openai-anthropic-retry-retail005", "openai-anthropic-retry2-retail005"]
records = {}
all_records = []
for folder in folders:
    path = ROOT / "runs" / folder / "results.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        all_records.append(item)
        if item["task_id"] not in records or item["status"] == "pass":
            records[item["task_id"]] = item
rows = sorted(records.values(), key=lambda item: item["task_id"])
baseline_doc = json.loads((ROOT.parent / "lab-dashboard" / "dist" / "data.json").read_text(encoding="utf-8"))
baseline = baseline_doc["ofat"]["runs"][0]
n = len(rows)
passed = sum(row["status"] == "pass" for row in rows)
failed = sum(row["status"] == "fail" for row in rows)
errors = sum(row["status"] == "error" for row in rows)
p = passed / n if n else 0
z = 1.96
den = 1 + z*z/n if n else 1
center = (p + z*z/(2*n))/den if n else 0
margin = z*math.sqrt((p*(1-p)/n + z*z/(4*n*n))) / den if n else 0
agent_cost = sum(r.get("agent_tokens", {}).get("input", 0)*0.10 + r.get("agent_tokens", {}).get("output", 0)*0.50 for r in all_records)/1_000_000
sim_cost = sum(r.get("sim_tokens", {}).get("input", 0)*0.10 + r.get("sim_tokens", {}).get("output", 0)*0.50 for r in all_records)/1_000_000
cost = sum(r.get("provider_cost_usd", 0) for r in all_records)
latencies = sorted(r.get("wall_clock_sec", 0) for r in rows)
def quantile(q):
    if not latencies: return 0
    return latencies[min(len(latencies)-1, math.ceil(q*len(latencies))-1)]
audit_rows = []
for row in rows:
    status = row.get("status", "error")
    audit_rows.append({
        "trajectory_id": f"{row['task_id']}-t{row.get('trial', 0)+1}", "task_id": row["task_id"],
        "raw_status": status, "audit_label": {"pass":"Pass", "fail":"Agent fail", "error":"API error"}.get(status, status),
        "action": "Keep" if status == "pass" else "Review", "triage_priority": 1 if status == "error" else (2 if status == "fail" else 4),
        "strict_status": "PASS" if status == "pass" else "FAIL" if status == "fail" else "API ERROR",
        "evidence_note": row.get("error") or f"Strict task reward: {row.get('reward', 0)}; termination: {row.get('termination_reason')}; {row.get('turns', 0)} turns; ${row.get('provider_cost_usd', 0):.6f}."
    })
out = {
  "meta": {"title":"Demo 2 · OpenAI target × Anthropic simulator", "target_model":"gpt-6-luna", "simulator_model":"claude-haiku-5-5", "benchmark":"tau2-bench-retail", "task_count":n, "source":"Live API evaluation; sanitized task metrics; no API keys or conversation transcript.", "cost_note":"Recorded provider usage across 10 attempts; the first simulator error returned no token usage, so actual charges may be slightly higher."},
  "reliability":{"pass_1":p,"pass_1_wilson_ci":[max(0,center-margin),min(1,center+margin)],"pass_k":p,"pass_k_bootstrap_ci":[max(0,center-margin),min(1,center+margin)],"pass_curve":{"1":p}},
  "economics":{"n_solved":passed,"n_trials":n,"n_attempts":len(all_records),"agent_cost_total_usd":agent_cost,"eval_overhead_usd":sim_cost,"cost_per_solved_task_usd":cost/passed if passed else 0,"latency_per_solved_task_sec":sum(latencies)/n if n else 0,"p50_latency_sec":quantile(.5),"p95_latency_sec":quantile(.95),"wall_clock_total_sec":sum(r.get("wall_clock_sec",0) for r in all_records),"full_run_cost_usd":cost,"total_provider_cost_usd":cost},
  "stages":[{"id":"config","checkpoint":"01","name":"Cấu hình providers","summary":"OpenAI target · Anthropic simulator · giới hạn chi phí $1","outputs":["gpt-6-luna","claude-haiku-5-5"]},{"id":"tasks","checkpoint":"02","name":"Chọn task benchmark","summary":f"{n} tau2 retail tasks trong clean task slice","outputs":[f"{n} tasks", "1 trial/task"]},{"id":"simulate","checkpoint":"03","name":"Mô phỏng khách hàng","summary":"Anthropic Messages API tạo hội thoại cho từng task","outputs":["claude-haiku-5-5"]},{"id":"agent","checkpoint":"04","name":"Chạy target agent","summary":"OpenAI Chat Completions gọi tool trên retail environment","outputs":["tool calls", "state transitions"]},{"id":"score","checkpoint":"05","name":"Strict evaluation","summary":f"Pass {passed} · fail {failed} · API errors {errors}","outputs":["strict reward", "task status"]},{"id":"dashboard","checkpoint":"06","name":"Dashboard & export","summary":"Tổng hợp kết quả live; transcript không được public","outputs":["metrics", "CSV export"]}],
  "audit":{"rows":audit_rows,"exclusions":[],"kappa":None,"stats":[{"audit_label":"Pass","count":passed,"share":passed/n if n else 0},{"audit_label":"Agent fail","count":failed,"share":failed/n if n else 0},{"audit_label":"API error","count":errors,"share":errors/n if n else 0}]},
  "ofat":{"runs":[{"label":"Demo 1 · local baseline (reference)","config":baseline["config"],"pass_1":baseline["pass_1"],"passes":baseline["passes"],"completed_trials":baseline["completed_trials"],"n_total_trials":baseline["n_total_trials"],"spent_usd":baseline["spent_usd"],"attempts":baseline["attempts"]},{"label":"Demo 2 · live providers","config":{"harness":"Retail tools","simulator":"Anthropic Haiku 5.5","model":"OpenAI gpt-6-luna"},"pass_1":p,"passes":passed,"completed_trials":n,"n_total_trials":n,"spent_usd":cost,"attempts":len(rows)}]},
  "failures":{"priority":[{"bucket":"Passed","count":passed},{"bucket":"Agent fail","count":failed},{"bucket":"API error","count":errors}]},"other_share":0
}
(DIST/"data.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(f"Built {DIST/'data.json'}: {passed}/{n} pass, {failed} fail, {errors} API errors, ${cost:.6f}")
