"""Облачная модель ответа Gemini (Google) — для сравнения с локальной Qwen2.5-3B (план диплома, этап 1).

GeminiClient повторяет интерфейс OllamaClient: chat(messages) → {"text", "prompt_tokens", "completion_tokens",
"latency_s", "cached", ...}, поэтому GroundedAnswerer, промпты и все проверки ответа те же, меняется только модель.

Настройки — в файле .env в корне проекта (он в .gitignore) или в переменных окружения:
    GEMINI_API_KEY          ключ из Google AI Studio (aistudio.google.com → Get API key)
    GEMINI_MODEL            модель, по умолчанию gemini-3.8-flash
    GEMINI_THINKING_LEVEL   глубина рассуждения: low, medium или high (по умолчанию low)
    GEMINI_MIN_INTERVAL_S   пауза между запросами в секундах (по умолчанию 1; на бесплатном уровне лимит запросов в минуту)

Проверка ключа одним запросом:  python -m src.cloud_llm

Особенности моделей Gemini 3.6+ (документация Gemini API, 01.12.2026):
- temperature, top_p и top_k игнорируются — ответы не строго повторяемы, поэтому все ответы кэшируются на диск
  и повторный прогон оценки берёт их из кэша;
- рассуждение (thinking) не отключается, только уровень low / medium / high; токены рассуждения оплачиваются
  как выходные и входят в completion_tokens;
- ключ передаётся только в заголовке x-goog-api-key (не в адресе), поэтому он не попадает ни в сообщения
  об ошибках, ни в кэш, ни в трассы Langfuse.
"""

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING_LEVEL = "low"
THINKING_LEVELS = ("low", "medium", "high")

# Цена стандартного тарифа, USD за 1 млн токенов: (действует до даты, не включая; вход; выход вместе с рассуждением).
# Источник — страница цен Gemini API, 01.12.2026. На бесплатном уровне запросы не оплачиваются — тогда это цена,
# которую стоил бы тот же прогон на платном.
GEMINI_PRICES: Dict[str, List[Tuple[Optional[str], float, float]]] = {
    "gemini-3.8-flash": [("2027-01-01", 0.75, 3.75), (None, 1.50, 7.50)],
}

# Временные ошибки, после которых запрос повторяется: лимит запросов, перегрузка и сбои сервера
RETRY_CODES = {429, 500, 502, 503, 504}

# Запросов в день на бесплатном уровне (AI Studio → Rate Limit, проект пользователя, 01.12.2026). Google считает
# и неудачные попытки (503, таймаут), поэтому клиент считает каждую попытку сам и останавливается на DAILY_SHARE
# лимита: запас на запросы из чата AI Studio и на расхождение счётчиков. GEMINI_DAILY_BUDGET в .env — свой предел.
GEMINI_RPD = {"gemini-3.5-flash-lite": 500, "gemini-3.1-flash-lite": 500, "gemini-3.8-flash": 20, "gemini-3.6-flash": 20}
DAILY_SHARE = 0.9
# Счётчик попыток по дням (сутки Google — по тихоокеанскому времени); папка кэша в .gitignore
USAGE_FILE = Path(__file__).resolve().parent.parent / "data" / "adilet" / "cache" / "gemini_requests.json"


def pacific_day() -> str:
    """Текущие сутки квот Gemini API: дневной лимит сбрасывается в полночь по тихоокеанскому времени."""
    from datetime import datetime, timedelta, timezone

    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()
    except Exception:  # нет базы часовых поясов (Windows без tzdata) — зимнее время UTC−8
        return datetime.now(timezone(timedelta(hours=-8))).date().isoformat()


class CloudLLMError(RuntimeError):
    """Облачная модель недоступна: нет ключа, ключ неверный, лимит исчерпан и т. п."""


def load_env_file(path: Path = ENV_FILE, prefix: str = "GEMINI_") -> Dict[str, str]:
    """Читает из .env переменные с именем на prefix и добавляет в os.environ те, что ещё не заданы; возвращает прочитанное.

    Значения из окружения важнее файла. Пустые значения («GEMINI_API_KEY=») пропускаются. Прочие переменные файла
    (например, ключи Langfuse) не трогаются: иначе клиент Gemini незаметно включал бы трассировку.
    """
    values: Dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip()
        if name.startswith("export "):
            name = name[len("export "):].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if value and name.startswith(prefix):
            values[name] = value
            os.environ.setdefault(name, value)
    return values


def gemini_price(model: str, day: Optional[date] = None) -> Optional[Tuple[float, float]]:
    """(вход, выход) в USD за 1 млн токенов на дату day; None — цена модели неизвестна."""
    day = day or date.today()
    base = re.sub(r"-\d{3}$", "", model)  # «gemini-3.8-flash-001» → «gemini-3.8-flash»
    for until, price_in, price_out in GEMINI_PRICES.get(base, []):
        if until is None or day.isoformat() < until:
            return price_in, price_out
    return None


def to_gemini(messages: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """Сообщения в формате Ollama/OpenAI → поля systemInstruction и contents запроса generateContent."""
    system = [m["content"] for m in messages if m["role"] == "system"]
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages if m["role"] != "system"
    ]
    body: Dict[str, Any] = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    return body


def _error_message(code: int, detail: str) -> Tuple[str, Optional[float], bool]:
    """Текст ошибки из ответа API, пауза из RetryInfo (retryDelay «30s») и признак исчерпанного ДНЕВНОГО лимита
    (QuotaFailure с quotaId «…PerDay…»): его повторы через минуту не помогут."""
    try:
        error = json.loads(detail).get("error", {})
    except (json.JSONDecodeError, AttributeError):
        return f"HTTP {code}: {detail[:300]}", None, False
    delay, daily = None, False
    for item in error.get("details", []) or []:
        match = re.fullmatch(r"([\d.]+)s", str(item.get("retryDelay", "")))
        if match:
            delay = float(match.group(1))
        for violation in item.get("violations", []) or []:
            if "perday" in str(violation.get("quotaId", "")).lower():
                daily = True
    return f"HTTP {code} {error.get('status', '')}: {error.get('message', '')}".strip(), delay, daily


class GeminiClient:
    """Клиент Gemini API (generateContent) на стандартной библиотеке с тем же интерфейсом, что OllamaClient.

    Ответы кэшируются в JSONL (cache_path): ключ — хеш модели, параметров и сообщений. Ключ API в кэш не пишется.
    Ключ нужен только для запроса к API: прогон целиком из кэша работает и без него.
    """

    provider = "google"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        thinking_level: Optional[str] = None,
        max_output_tokens: int = 4096,
        timeout: float = 120.0,
        retries: int = 10,
        min_interval_s: Optional[float] = None,
        cache_path: Optional[str] = None,
        url: str = GEMINI_URL,
    ):
        """max_output_tokens включает токены рассуждения (при нехватке ответ обрезается — finish_reason MAX_TOKENS),
        поэтому он заметно больше, чем num_predict = 400 у локальной модели. retries — повторы при 429 и 5xx
        с растущей паузой (или паузой, которую назвал сервер)."""
        load_env_file()
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        level = (thinking_level or os.environ.get("GEMINI_THINKING_LEVEL") or DEFAULT_THINKING_LEVEL).lower()
        if level not in THINKING_LEVELS:
            raise ValueError(f"GEMINI_THINKING_LEVEL: {level!r}, ожидается одно из {THINKING_LEVELS}")
        self._api_key = api_key
        self.endpoint = url.rstrip("/")
        self.options = {"thinking_level": level, "max_output_tokens": max_output_tokens}
        self.timeout = timeout
        self.retries = retries
        interval = min_interval_s if min_interval_s is not None else os.environ.get("GEMINI_MIN_INTERVAL_S", "1")
        self.min_interval_s = float(interval)
        budget = os.environ.get("GEMINI_DAILY_BUDGET")
        rpd = GEMINI_RPD.get(re.sub(r"-\d{3}$", "", self.model))
        # Предел попыток в сутки: свой из .env или 90 % дневного лимита; None — лимит модели неизвестен, не считаем
        self.daily_budget = int(budget) if budget else (int(rpd * DAILY_SHARE) if rpd else None)
        self._last_request = 0.0
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self._cache[record["key"]] = record["response"]

    def __repr__(self) -> str:  # без ключа
        return f"GeminiClient(model={self.model!r}, options={self.options!r})"

    @property
    def api_key(self) -> str:
        key = self._api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise CloudLLMError(
                "Не задан GEMINI_API_KEY: создайте ключ в Google AI Studio (aistudio.google.com → Get API key) "
                "и впишите его в файл .env в корне проекта строкой GEMINI_API_KEY=..."
            )
        return key

    def _key(self, messages: Sequence[Dict[str, str]]) -> str:
        payload = json.dumps([self.model, self.options, list(messages)], ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def request_body(self, messages: Sequence[Dict[str, str]]) -> Dict[str, Any]:
        # temperature не передаётся: Gemini 3.6+ его игнорирует и предупреждает об устаревшем параметре
        return {
            **to_gemini(messages),
            "generationConfig": {
                "maxOutputTokens": self.options["max_output_tokens"],
                "thinkingConfig": {"thinkingLevel": self.options["thinking_level"]},
            },
        }

    def requests_today(self) -> int:
        """Сколько попыток к этой модели клиент уже сделал за текущие сутки квот (по счётчику USAGE_FILE)."""
        try:
            usage = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 0
        return int(usage.get(pacific_day(), {}).get(self.model, 0))

    def _count_attempt(self) -> None:
        """Перед каждой попыткой: остановиться на дневном пределе, иначе прибавить 1 к счётчику."""
        day = pacific_day()
        try:
            usage = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            usage = {}
        used = int(usage.get(day, {}).get(self.model, 0))
        if self.daily_budget is not None and used >= self.daily_budget:
            raise CloudLLMError(
                f"Gemini ({self.model}): сегодня уже {used} попыток — это предел {self.daily_budget} "
                f"({int(DAILY_SHARE * 100)} % дневного лимита бесплатного уровня), дальше не иду. Полученные ответы в кэше: "
                "запустите ту же команду после сброса лимита (13:00 по Астане, летом 12:00) — продолжит с места."
            )
        usage.setdefault(day, {})[self.model] = used + 1
        USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        USAGE_FILE.write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")

    def _post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        request = urllib.request.Request(
            f"{self.endpoint}/models/{self.model}:generateContent",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        for attempt in range(self.retries + 1):
            wait = self.min_interval_s - (time.time() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._count_attempt()
            self._last_request = time.time()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                # Время только успешного запроса, без пауз между повторами
                self.last_latency_s = round(time.time() - self._last_request, 3)
                return data
            except urllib.error.HTTPError as e:
                message, delay, daily = _error_message(e.code, e.read().decode("utf-8", errors="replace"))
                if daily:
                    raise CloudLLMError(
                        f"Gemini ({self.model}): исчерпан дневной лимит запросов бесплатного уровня ({message}). "
                        "Полученные ответы сохранены в кэше: запустите ту же команду после сброса лимита "
                        "(полночь по тихоокеанскому времени — 13:00 по Астане, летом 12:00), уже полученные ответы повторно не запрашиваются."
                    ) from None
                if e.code not in RETRY_CODES or attempt == self.retries:
                    raise CloudLLMError(f"Gemini ({self.model}): {message}") from None
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if attempt == self.retries:
                    raise CloudLLMError(f"Gemini ({self.model}) недоступен: {e}") from None
                message, delay = str(e), None
            delay = delay if delay is not None else min(5.0 * 2 ** attempt, 120.0)
            print(f"  Gemini: {message[:160]} — повтор {attempt + 1}/{self.retries} через {delay:.0f} с", flush=True)
            time.sleep(delay)
        raise AssertionError("недостижимо")

    def chat(self, messages: Sequence[Dict[str, str]]) -> Dict[str, Any]:
        """Возвращает {"text", "prompt_tokens", "completion_tokens", "latency_s", "cached", ...}.

        completion_tokens — оплачиваемый выход: ответ + рассуждение (отдельно — answer_tokens и thoughts_tokens).
        Пустой text — ответа нет (блокировка или обрезка, причина в finish_reason); такой ответ GroundedAnswerer отклонит.
        """
        key = self._key(messages)
        if key in self._cache:
            return {**self._cache[key], "cached": True}

        data = self._post(self.request_body(messages))
        latency = self.last_latency_s
        candidates = data.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        usage = data.get("usageMetadata") or {}
        answer_tokens = usage.get("candidatesTokenCount") or 0
        thoughts = usage.get("thoughtsTokenCount") or 0
        finish = candidate.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason") or "NO_CANDIDATES"
        result: Dict[str, Any] = {
            "text": text,
            "prompt_tokens": usage.get("promptTokenCount"),
            "completion_tokens": answer_tokens + thoughts,
            "answer_tokens": answer_tokens,
            "thoughts_tokens": thoughts,
            "latency_s": latency,
            "finish_reason": finish,
            "model_version": data.get("modelVersion"),
            "response_id": data.get("responseId"),
            "date": date.today().isoformat(),
        }
        price = gemini_price(self.model)
        if price and result["prompt_tokens"] is not None:
            cost_in = result["prompt_tokens"] * price[0] / 1e6
            cost_out = result["completion_tokens"] * price[1] / 1e6
            result["cost_details"] = {"input": round(cost_in, 8), "output": round(cost_out, 8),
                                      "total": round(cost_in + cost_out, 8)}
        self._cache[key] = result
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": result}, ensure_ascii=False) + "\n")
        return {**result, "cached": False}


def is_cloud_model(model: Optional[str]) -> bool:
    """Модель облачная (Gemini), а не локальная модель Ollama."""
    return bool(model) and model.lower().startswith("gemini")


def main() -> None:
    """Проверка ключа и модели одним коротким запросом (без кэша)."""
    for stream in (sys.stdout, sys.stderr):
        if stream.encoding and stream.encoding.lower() != "utf-8":
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass
    client = GeminiClient()
    print(f"Модель {client.model}, рассуждение {client.options['thinking_level']}; запрос...", flush=True)
    try:
        response = client.chat([
            {"role": "system", "content": "Отвечай кратко, на русском языке."},
            {"role": "user", "content": "Как называется столица Республики Казахстан? Ответь одним словом."},
        ])
    except CloudLLMError as e:
        sys.exit(f"Ошибка: {e}")
    cost = (response.get("cost_details") or {}).get("total")
    print(f"Ответ: {response['text']!r} (finish_reason {response['finish_reason']})")
    print(f"Версия модели: {response['model_version']}; токены: вход {response['prompt_tokens']}, "
          f"ответ {response['answer_tokens']}, рассуждение {response['thoughts_tokens']}; "
          f"{response['latency_s']} с" + (f"; стоимость на платном тарифе ${cost:.6f}" if cost is not None else ""))


if __name__ == "__main__":
    main()
