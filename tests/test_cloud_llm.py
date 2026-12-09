"""Клиент Gemini (src/cloud_llm.py) без сети: формат запроса, разбор ответа, кэш, повторы, ключ не утекает."""

import io
import json
import urllib.error
from datetime import date

import pytest

import src.cloud_llm as cloud
from src.cloud_llm import CloudLLMError, GeminiClient, gemini_price, is_cloud_model, load_env_file, to_gemini
from src.generation import OllamaClient, make_llm_client

KEY = "test-key-AIza-secret"
MESSAGES = [
    {"role": "system", "content": "Ты помощник."},
    {"role": "user", "content": "Срок аренды?"},
]
RESPONSE = {
    "candidates": [{
        "content": {"role": "model", "parts": [
            {"text": "размышление", "thought": True},
            {"text": "Срок аренды — до 49 лет [1]."},
        ]},
        "finishReason": "STOP",
    }],
    "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 20, "thoughtsTokenCount": 80, "totalTokenCount": 1100},
    "modelVersion": "gemini-3.8-flash-001",
    "responseId": "abc",
}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def http_error(code: int, body: dict) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example", code, "err", {}, io.BytesIO(json.dumps(body).encode("utf-8")))


@pytest.fixture
def no_env(monkeypatch, tmp_path):
    """Без настоящего .env и переменных Gemini из окружения."""
    monkeypatch.setattr(cloud, "ENV_FILE", tmp_path / "нет.env")
    monkeypatch.setattr(cloud.load_env_file, "__defaults__", (tmp_path / "нет.env", "GEMINI_"))
    monkeypatch.setattr(cloud, "USAGE_FILE", tmp_path / "gemini_requests.json")
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_THINKING_LEVEL", "GEMINI_MIN_INTERVAL_S", "GEMINI_DAILY_BUDGET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cloud.time, "sleep", lambda s: None)


def fake_urlopen(monkeypatch, *outcomes):
    """Подменяет urlopen: по очереди отдаёт ответы (dict) или бросает исключения; возвращает список запросов."""
    calls = []
    queue = list(outcomes)

    def urlopen(request, timeout=None):
        calls.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeResponse(json.dumps(item).encode("utf-8"))

    monkeypatch.setattr(cloud.urllib.request, "urlopen", urlopen)
    return calls


def test_to_gemini_roles_and_system():
    body = to_gemini(MESSAGES + [{"role": "assistant", "content": "Ответ"}, {"role": "user", "content": "Ещё?"}])
    assert body["systemInstruction"] == {"parts": [{"text": "Ты помощник."}]}
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][0]["parts"] == [{"text": "Срок аренды?"}]


def test_request_format_and_key_only_in_header(no_env, monkeypatch):
    calls = fake_urlopen(monkeypatch, RESPONSE)
    GeminiClient(api_key=KEY, min_interval_s=0).chat(MESSAGES)
    request = calls[0]
    assert request.full_url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"
    assert KEY not in request.full_url
    assert request.get_header("X-goog-api-key") == KEY
    body = json.loads(request.data.decode("utf-8"))
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert "temperature" not in body["generationConfig"]  # Gemini 3.6+ его игнорирует


def test_parse_response_skips_thoughts_and_counts_cost(no_env, monkeypatch):
    fake_urlopen(monkeypatch, RESPONSE)
    response = GeminiClient(api_key=KEY, min_interval_s=0).chat(MESSAGES)
    assert response["text"] == "Срок аренды — до 49 лет [1]."
    assert response["prompt_tokens"] == 1000 and response["completion_tokens"] == 100
    assert response["answer_tokens"] == 20 and response["thoughts_tokens"] == 80
    assert response["finish_reason"] == "STOP" and response["model_version"] == "gemini-3.8-flash-001"
    price_in, price_out = gemini_price("gemini-3.8-flash")
    assert response["cost_details"]["total"] == pytest.approx((1000 * price_in + 100 * price_out) / 1e6)
    assert response["cached"] is False


def test_blocked_prompt_gives_empty_text(no_env, monkeypatch):
    fake_urlopen(monkeypatch, {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 10}})
    response = GeminiClient(api_key=KEY, min_interval_s=0).chat(MESSAGES)
    assert response["text"] == "" and response["finish_reason"] == "SAFETY"


def test_cache_without_key(no_env, monkeypatch, tmp_path):
    cache = tmp_path / "llm_gemini.jsonl"
    calls = fake_urlopen(monkeypatch, RESPONSE)
    GeminiClient(api_key=KEY, min_interval_s=0, cache_path=str(cache)).chat(MESSAGES)
    assert KEY not in cache.read_text(encoding="utf-8")
    # Новый клиент без ключа берёт ответ из кэша и в сеть не ходит
    again = GeminiClient(cache_path=str(cache)).chat(MESSAGES)
    assert again["cached"] is True and again["text"].startswith("Срок аренды") and len(calls) == 1
    # Другие параметры — другой ключ кэша
    with pytest.raises(CloudLLMError, match="GEMINI_API_KEY"):
        GeminiClient(thinking_level="high", cache_path=str(cache)).chat(MESSAGES)


def test_retry_on_rate_limit_uses_server_delay(no_env, monkeypatch):
    waits = []
    monkeypatch.setattr(cloud.time, "sleep", waits.append)
    limit = http_error(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded",
                                       "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17s"}]}})
    calls = fake_urlopen(monkeypatch, limit, http_error(503, {"error": {"status": "UNAVAILABLE"}}), RESPONSE)
    response = GeminiClient(api_key=KEY, min_interval_s=0).chat(MESSAGES)
    assert response["text"] and len(calls) == 3
    assert 17.0 in waits and 10.0 in waits  # пауза из RetryInfo, затем 5 · 2¹


def test_daily_quota_stops_without_retries(no_env, monkeypatch):
    daily = http_error(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "40s"}]}})
    calls = fake_urlopen(monkeypatch, daily)
    with pytest.raises(CloudLLMError, match="дневной лимит"):
        GeminiClient(api_key=KEY, min_interval_s=0).chat(MESSAGES)
    assert len(calls) == 1


def test_daily_budget_counts_every_attempt_and_stops(no_env, monkeypatch):
    monkeypatch.setenv("GEMINI_DAILY_BUDGET", "3")
    busy = http_error(503, {"error": {"status": "UNAVAILABLE"}})
    calls = fake_urlopen(monkeypatch, busy, RESPONSE, RESPONSE)
    client = GeminiClient(api_key=KEY, min_interval_s=0)
    client.chat(MESSAGES)                       # 2 попытки: 503 и успех — обе считаются
    assert client.requests_today() == 2
    client.chat(MESSAGES + [{"role": "user", "content": "ещё"}])
    assert client.requests_today() == 3
    with pytest.raises(CloudLLMError, match="предел 3"):
        client.chat(MESSAGES + [{"role": "user", "content": "и ещё"}])
    assert len(calls) == 3                      # четвёртой попытки к API не было
    # Ответ из кэша предел не тратит
    assert client.chat(MESSAGES)["cached"] is True


def test_default_budget_is_share_of_free_limit(no_env):
    assert GeminiClient("gemini-3.5-flash-lite").daily_budget == 450
    assert GeminiClient("gemini-3.8-flash").daily_budget == 18
    assert GeminiClient("gemini-unknown").daily_budget is None


def test_bad_key_error_has_no_key_and_no_retry(no_env, monkeypatch):
    calls = fake_urlopen(monkeypatch, http_error(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                                                                 "message": "API key not valid."}}))
    with pytest.raises(CloudLLMError) as e:
        GeminiClient(api_key=KEY, min_interval_s=0).chat(MESSAGES)
    assert "API key not valid" in str(e.value) and KEY not in str(e.value) and len(calls) == 1
    assert e.value.__cause__ is None


def test_repr_hides_key(no_env):
    assert KEY not in repr(GeminiClient(api_key=KEY))


def test_env_file_does_not_override_environment(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("# комментарий\nGEMINI_MODEL=gemini-x\nGEMINI_API_KEY=\nGEMINI_THINKING_LEVEL=\"medium\"  \n"
                   "GEMINI_MIN_INTERVAL_S=4 # пауза\nLANGFUSE_TEST_ONLY_KEY=секрет\n", encoding="utf-8")
    monkeypatch.delenv("LANGFUSE_TEST_ONLY_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "из-окружения")
    for name in ("GEMINI_API_KEY", "GEMINI_THINKING_LEVEL", "GEMINI_MIN_INTERVAL_S"):
        monkeypatch.delenv(name, raising=False)
    values = load_env_file(env)
    assert values == {"GEMINI_MODEL": "gemini-x", "GEMINI_THINKING_LEVEL": "medium", "GEMINI_MIN_INTERVAL_S": "4"}
    import os
    assert os.environ["GEMINI_MODEL"] == "из-окружения" and "GEMINI_API_KEY" not in os.environ
    assert "LANGFUSE_TEST_ONLY_KEY" not in os.environ  # чужие переменные .env не трогаются


def test_settings_from_environment(no_env, monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.6-flash")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "HIGH")
    client = GeminiClient()
    assert client.model == "gemini-3.6-flash" and client.options["thinking_level"] == "high"
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "off")
    with pytest.raises(ValueError):
        GeminiClient()


def test_price_by_date():
    assert gemini_price("gemini-3.8-flash", date(2026, 12, 31)) == (0.75, 3.75)
    assert gemini_price("gemini-3.8-flash", date(2027, 1, 1)) == (1.50, 7.50)
    assert gemini_price("gemini-3.8-flash-001", date(2026, 12, 1)) == (0.75, 3.75)
    assert gemini_price("gemini-unknown") is None


def test_make_llm_client(no_env):
    assert is_cloud_model("gemini-3.8-flash") and not is_cloud_model("qwen2.5:3b") and not is_cloud_model(None)
    assert isinstance(make_llm_client("gemini-3.8-flash"), GeminiClient)
    assert isinstance(make_llm_client("qwen2.5:3b"), OllamaClient)
