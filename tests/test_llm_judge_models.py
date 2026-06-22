from PIL import Image

from pic_selecter import llm_judge


def test_split_model_ref_prefers_explicit_provider():
    assert llm_judge._split_model_ref("ollama:qwen3-vl:8b") == ("ollama", "qwen3-vl:8b")
    assert llm_judge._split_model_ref("ark:doubao-seed") == ("ark", "doubao-seed")


def test_split_model_ref_keeps_seed_models_on_ark_for_backcompat():
    assert llm_judge._split_model_ref("doubao-seed-2-0-mini") == ("ark", "doubao-seed-2-0-mini")


def test_parse_judgement_json_strips_thinking_and_code_fences():
    parsed = llm_judge._parse_judgement_json(
        '<think>draft</think>\n```json\n{"verdict":"reject","reason":"半闭眼"}\n```'
    )
    assert parsed == {"verdict": "reject", "reason": "半闭眼"}


def test_parse_expert_eval_json_normalizes_fields():
    parsed = llm_judge._parse_expert_eval_json(
        """
        ```json
        {
          "verdict": "reject",
          "waste_confidence": 0.86,
          "reason": "主体失焦",
          "quality_score": 32,
          "selection_advice": "不要进入最终候选",
          "artistic_intent": "none",
          "preserve_artistic": false
        }
        ```
        """
    )
    assert parsed["verdict"] == "reject"
    assert parsed["waste_confidence"] == 0.86
    assert parsed["quality_score"] == 32
    assert parsed["preserve_artistic"] is False


def test_worker_limit_uses_local_default_for_ollama(monkeypatch):
    monkeypatch.delenv("OLLAMA_MAX_WORKERS", raising=False)
    monkeypatch.setenv("ARK_MAX_WORKERS", "20")
    assert llm_judge.worker_limit_for_model("ollama:qwen3-vl:8b") == 1
    assert llm_judge.worker_limit_for_model("ark:doubao-seed") == 20


def test_list_models_prefers_qwen3_vl_8b(monkeypatch):
    models = [
        {
            "id": "ollama:qwen3-vl:30b",
            "provider": "ollama",
            "tier": "vision",
            "model": "qwen3-vl:30b",
            "vision": True,
            "selectable": True,
        },
        {
            "id": "ollama:qwen3-vl:8b",
            "provider": "ollama",
            "tier": "vision",
            "model": "qwen3-vl:8b",
            "vision": True,
            "selectable": True,
        },
    ]
    monkeypatch.setattr(llm_judge, "_list_ollama_models", lambda: (models, {"available": True}))

    result = llm_judge.list_models(include_ark=False)

    assert result["default_model"] == "ollama:qwen3-vl:8b"


def test_strip_thinking_text_handles_closed_and_unclosed_tags():
    assert llm_judge._strip_thinking_text("<think>draft</think>\n最终建议") == "最终建议"
    assert llm_judge._strip_thinking_text("<think>draft without close") == ""


def test_ollama_chat_suppresses_and_uses_thinking_fallback(monkeypatch):
    calls = []

    def fake_post(path, payload, timeout=None):
        calls.append((path, payload, timeout))
        return {"message": {"content": "<think>draft</think>\n可展示答案"}}

    monkeypatch.setattr(llm_judge, "_ollama_post", fake_post)

    result = llm_judge._ollama_chat("qwen3:14b", "请回答")

    assert result == "可展示答案"
    assert calls[0][1]["think"] is False
    assert calls[0][1]["keep_alive"] == -1
    assert calls[0][1]["messages"][0]["content"] == "请回答"

    monkeypatch.setattr(
        llm_judge,
        "_ollama_post",
        lambda path, payload, timeout=None: {"message": {"content": "", "thinking": "secret"}},
    )
    assert llm_judge._ollama_chat("qwen3:14b", "请回答") == "secret"

    monkeypatch.setattr(
        llm_judge,
        "_ollama_post",
        lambda path, payload, timeout=None: {"message": {"content": "", "thinking": "<think>fallback json"}},
    )
    assert llm_judge._ollama_chat(
        "qwen3:14b",
        "请回答",
        allow_thinking_fallback=True,
    ) == "fallback json"


def test_ollama_keep_alive_value_preserves_duration_strings(monkeypatch):
    monkeypatch.delenv("OLLAMA_KEEP_ALIVE", raising=False)
    assert llm_judge._ollama_keep_alive_value() == -1

    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "0")
    assert llm_judge._ollama_keep_alive_value() == 0

    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "30m")
    assert llm_judge._ollama_keep_alive_value() == "30m"


def test_compare_images_ollama_cleans_thinking(monkeypatch, tmp_path):
    left = tmp_path / "left.jpg"
    right = tmp_path / "right.jpg"
    Image.new("RGB", (32, 32), (200, 10, 10)).save(left)
    Image.new("RGB", (32, 32), (10, 10, 200)).save(right)

    calls = []
    monkeypatch.setattr(llm_judge, "_ensure_ollama_model", lambda model: {"name": model})
    monkeypatch.setattr(llm_judge, "_ollama_reasoning_model", lambda model: "qwen3:14b")
    monkeypatch.setattr(llm_judge, "_ensure_ollama_completion_model", lambda model: {"name": model})

    def fake_post(path, payload, timeout=None):
        calls.append(payload)
        if len(calls) == 1:
            return {"message": {"content": '{"strengths":"表情自然","flaws":"无"}'}}
        if len(calls) == 2:
            return {"message": {"content": '{"strengths":"构图稳定","flaws":"轻微虚焦"}'}}
        return {"message": {"content": "<think>do not show</think>\n建议：留左图"}}

    monkeypatch.setattr(llm_judge, "_ollama_post", fake_post)

    result = llm_judge.compare_images(str(left), str(right), model="ollama:qwen3-vl:8b")

    assert result == "建议：留左图"
    assert "<think>" not in result
    assert calls[0]["messages"][0]["images"]
    assert len(calls[0]["messages"][0]["images"]) == 1
    assert len(calls[1]["messages"][0]["images"]) == 1
    assert "images" not in calls[2]["messages"][0]
    assert calls[2]["model"] == "qwen3:14b"
    assert calls[0]["options"]["num_predict"] == 640
