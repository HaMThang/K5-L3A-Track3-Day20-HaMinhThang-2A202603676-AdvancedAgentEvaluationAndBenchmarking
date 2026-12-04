# Demo 2 dashboard

Static dashboard for the live OpenAI target x Anthropic simulator evaluation. It publishes only aggregate metrics and task outcome summaries; provider keys and conversation transcripts stay local.

## Refresh the data

From the `demo2-openai-anthropic` project root, run:

```powershell
..\.venv\Scripts\python.exe dashboard/build_live_data.py
```

The builder combines the initial run with the retry for `retail_005` and writes `dashboard/dist/data.json`.

## Preview

```powershell
python -m http.server 38992 --directory dashboard/dist
```

Open `http://127.0.0.1:38992/`.
