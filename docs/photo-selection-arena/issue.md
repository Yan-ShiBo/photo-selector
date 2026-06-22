# Issue Record

## Symptoms

The arena workflow had four user-visible failures:

1. The AI compare panel often ended with "network request failed" instead of showing why comparison failed.
2. Qwen sometimes returned hidden thinking output, including `<think>` tags, and the compare feature treated that as unusable content.
3. Clicking the left or right photo overlapped two meanings: zooming and choosing that side.
4. The page needed clearer group progress so users know how many similar-photo groups exist and which group is being processed.

## Root Causes

- Ollama `keep_alive` must be sent as a JSON number for the default `-1` value. Sending the string `"-1"` makes newer Ollama parse it as a duration and reject it.
- `qwen3-vl:8b` can return data in `message.thinking` while `message.content` is empty. Rejecting all thinking-only responses breaks local Qwen workflows.
- Sending two images to `qwen3-vl:8b` in one request is less reliable than single-image observation. The model can behave as if only one image is visible.
- The frontend previously depended on runtime DOM mutation to turn shortcut labels into left/right buttons.
- HTTP 500 responses from `/api/compare_images` made the UI show a generic network failure even when the backend had a useful model error.

## Resolution

- `keep_alive` is normalized by `_ollama_keep_alive_value()`: unset/default is integer `-1`; duration strings such as `30m` are preserved.
- `_ollama_chat()` sends `think:false` as a hint, strips visible `<think>` tags, and falls back to `message.thinking` when Qwen returns no visible `content`.
- `compare_images()` now uses a three-step local chain:
  1. `qwen3-vl:8b` observes the left image only.
  2. `qwen3-vl:8b` observes the right image only.
  3. `qwen3:14b` compares the two observation JSON blocks and writes the final Chinese recommendation.
- If the final reasoning call fails, a deterministic fallback builds a concise comparison from the two observations instead of returning HTTP 500.
- The left/right pick buttons are static HTML controls. Photo click only zooms.
- `/api/compare_images` returns `{ "ok": false, "error": "..." }` for model failures, so the UI can display the real reason.
