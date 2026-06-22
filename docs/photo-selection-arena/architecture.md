# Architecture

## Local Model Split

The arena workflow uses the existing local Ollama-first design:

- Vision model: `ollama:qwen3-vl:8b`
- Reasoning model: `qwen3:14b`
- Default Ollama endpoint: `http://localhost:11434`

The vision model is responsible for image observation. The reasoning model is responsible for final selection language and tradeoff judgment.

## Two-Image Compare Flow

```mermaid
flowchart TD
  UI["Arena UI: AI compare button"] --> API["POST /api/compare_images"]
  API --> Guard["Resolve paths and enforce current session folder"]
  Guard --> Left["qwen3-vl:8b observes left image"]
  Guard --> Right["qwen3-vl:8b observes right image"]
  Left --> Reason["qwen3:14b compares observation JSON"]
  Right --> Reason
  Reason --> Clean["Strip think tags and normalize text"]
  Clean --> Result["{ok:true,result}"]
  Reason -->|failure| Fallback["Build deterministic recommendation from observations"]
  Fallback --> Result
```

## API Contracts

`POST /api/compare_images`

Input:

```json
{
  "path_left": "absolute path inside current session folder",
  "path_right": "absolute path inside current session folder"
}
```

Success:

```json
{
  "ok": true,
  "result": "1. 关键差异：...\n2. 建议：...\n3. 理由：..."
}
```

Model failure:

```json
{
  "ok": false,
  "error": "specific backend/model error"
}
```

Invalid path or missing session still uses HTTP error status because it is a request/session problem, not a model comparison failure.

## Safety Boundaries

- Compare paths must resolve inside the current session folder.
- Local Ollama requests default to one worker elsewhere in the pipeline to avoid saturating the machine.
- Compare images are compressed before being sent to Ollama; the defaults are controlled by `OLLAMA_COMPARE_IMAGE_MAX_SIDE` and `OLLAMA_COMPARE_IMAGE_MAX_BYTES`.
