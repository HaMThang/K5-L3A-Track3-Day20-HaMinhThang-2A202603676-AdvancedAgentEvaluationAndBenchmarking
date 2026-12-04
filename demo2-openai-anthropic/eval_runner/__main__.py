import argparse
import json

from .runner import run


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m eval_runner")
    p.add_argument("--benchmark", required=True, choices=["tau2-bench-retail", "bfcl-multi-turn"])
    p.add_argument("--task-ids", required=True)
    p.add_argument("--n-trials", type=int, default=1)
    p.add_argument("--max-budget-usd", type=float, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--harness", default="team", choices=["team", "ref"])
    p.add_argument("--simulator", default="local", choices=["local", "ref"])
    p.add_argument("--model", default="team", choices=["team", "ref"])
    p.add_argument("--config", default=None)
    a = p.parse_args()
    kw = {"config_path": a.config} if a.config else {}
    summary = run(a.benchmark, a.task_ids, a.n_trials, a.max_budget_usd, a.output_dir, harness=a.harness,
                  simulator=a.simulator, model=a.model, limit=a.limit, **kw)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
