# Lab 20 — Demo 2 (OpenAI target + Anthropic simulator)

This is an isolated copy of the first lab workspace. It uses the pinned local tau2 retail environment, but calls the OpenAI API for the target agent and the Anthropic Messages API for the customer simulator. It does not edit or replace Demo 1.

## Models and credentials

- Target: `gpt-6-luna` by default (`OPENAI_MODEL` can override it).
- User simulator: `claude-haiku-5-5` by default (`ANTHROPIC_MODEL` can override it).
- Credentials: `TARGET_API_KEY` and `SIMULATOR_API_KEY` are read from the process environment or an external `.env`. The clone deliberately contains no `.env` and no key is written to logs or the dashboard.

## Run a capped evaluation

The default evaluation uses the cleaned retail task slice, one trial per task, up to eight tasks, and a $1.00 hard budget:

```powershell
..\.venv\Scripts\python.exe -m eval_runner.live --limit 8 --n-trials 1 --max-budget-usd 1.00
```

Run from this directory. The external `.env` in the parent lab directory is used automatically. Results are written to `runs/openai-anthropic-demo/` with token usage, provider cost, final database hashes, and tool/message traces.

## Rebuild and view Demo 2 dashboard

After the evaluation:

```powershell
..\.venv\Scripts\python.exe dashboard\build_live_data.py
..\.venv\Scripts\python.exe -m http.server 38992 --directory dashboard\dist
```

Open `http://127.0.0.1:38992`. The dashboard shows the live provider score, offline comparison baseline, actual run costs, task outcomes, and per-task conversation evidence. Never copy `.env` into `dashboard\dist` or the Site source repository.
