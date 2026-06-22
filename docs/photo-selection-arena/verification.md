# Verification

## Static and Unit Checks

Run from `D:\photo-selector`:

```powershell
python -m pytest tests -q
node --check static\app.js
python -m py_compile app.py pic_selecter\llm_judge.py
```

Expected result after the fix:

```text
51 passed
```

## Local Ollama Checks

Confirm local models:

```powershell
ollama list
```

Required models:

- `qwen3-vl:8b`
- `qwen3:14b`

The live verification used a temporary two-image call to:

```python
llm_judge.compare_images(left, right, model="ollama:qwen3-vl:8b")
```

Observed behavior:

- `keep_alive` was integer `-1`, not string `"-1"`;
- the call returned Chinese visible text;
- no `<think>` tag appeared in the result;
- the result included a recommendation line.

## Web Service Smoke Check

Start the local app:

```powershell
.venv\Scripts\python.exe app.py --port 5057 --runtime gpu --no-browser
```

Smoke endpoint:

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:5057/api/status -UseBasicParsing
```

`ready:false` is expected before a folder/session is selected.
