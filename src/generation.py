"""Генерация ответа по найденным фрагментам закона с защитой от галлюцинаций.

Языковая модель (по умолчанию Qwen2.5-3B, запускается локально через Ollama) получает вопрос
и k лучших чанков после реранкера и формулирует ответ только по ним. Галлюцинацией считается
утверждение, которого нет в найденных фрагментах, а также ответ не на заданный вопрос
(модель переписала соседний фрагмент не по теме). Защита в три слоя:

1. Порог уверенности поиска: если лучший фрагмент получил от реранкера оценку ниже порога,
   нужного закона в найденном, скорее всего, нет — система отказывает, не вызывая модель.
2. Промпт: отвечать только по фрагменту, который отвечает на вопрос, ставить ссылки [n],
   при отсутствии ответа — фиксированная фраза отказа; температура 0 (детерминированный вывод).
   Ответ без текста или со ссылкой на несуществующий фрагмент запрашивается ещё один раз.
3. Проверка готового ответа (verify_answer и judge):
   - каждое число ответа (дата, срок, сумма, номер статьи или пункта) есть во фрагментах;
   - слова каждого предложения ответа в основном встречаются во фрагментах (доля основ
     слов не ниже порога) — модель не добавила сведений «от себя»;
   - кроме ссылок [n] в ответе есть текст; ссылки на несуществующие фрагменты (модель пишет
     номер пункта статьи вместо номера фрагмента) убираются из ответа, а не отклоняют его;
   - ответ относится к вопросу: тот же реранкер оценивает пару «вопрос — ответ»;
   - ответ следует из цитируемых фрагментов (NLI, src/nli.py; включается, когда порог подобран).
   Не прошедший проверку ответ не показывается: вместо него — цитата лучшего фрагмента закона.

Пороги подбирает eval_generation.py на validation: каждая проверка отбраковывает не больше 5%
хороших ответов (нужный фрагмент найден, модель ответила).

Номера статей в списке источников берутся из метаданных чанков (src/corpus.py), а не из текста модели.
"""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.number_words import numbers_in_words
from src.retriever import tokenize_legal_text
from src.text_norm import get_normalizer
from src.resources import ollama_placement
from src.tracing import span

DEFAULT_LLM = "qwen2.5:3b"
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
# Сколько лучших чанков после реранкера получает модель: при Hit@1 ≈ 0,69 одного мало,
# а Hit@3 заметно выше; три чанка по 500 символов — около 700 токенов промпта
DEFAULT_TOP_K = 3

# Пороги по умолчанию — если eval_generation.py ещё не подбирал их на validation.
# min_retrieval_score и min_answer_relevance — в шкале оценок реранкера, для которого подобраны;
# min_entailment — вероятность NLI; пока порог не подобран (None), модель NLI не загружается
DEFAULT_PARAMS = {"min_retrieval_score": 0.5, "min_sentence_support": 0.6, "min_answer_relevance": 0.5, "min_entailment": None}
RERANKER_PARAMS = ("min_retrieval_score", "min_answer_relevance")

STATUS_ANSWERED = "answered"      # ответ прошёл проверку
STATUS_NO_CONTEXT = "no_context"  # поиск не нашёл уверенного фрагмента, модель не вызывалась
STATUS_REFUSED = "refused"        # модель сама ответила, что во фрагментах ответа нет
STATUS_UNVERIFIED = "unverified"  # ответ не прошёл проверку и заменён цитатой закона

REFUSAL = {
    "rus": "В найденных фрагментах закона ответа нет.",
    "kaz": "Табылған заң үзінділерінде жауап жоқ.",
}
UNVERIFIED = {
    "rus": "Не удалось сформировать ответ, полностью подтверждённый текстом закона. Ниже — наиболее подходящий фрагмент.",
    "kaz": "Заң мәтінімен толық расталған жауап құрастыру мүмкін болмады. Төменде — ең сәйкес үзінді.",
}
# Ядро фразы отказа для распознавания (модель может слегка изменить формулировку)
REFUSAL_CORE = {"rus": "ответа нет", "kaz": "жауап жоқ"}

SYSTEM_PROMPT = {
    "rus": (
        "Ты помощник по законодательству Республики Казахстан. Тебе даны пронумерованные фрагменты "
        "нормативных правовых актов и вопрос.\n"
        "Правила:\n"
        "1. Отвечай только на основе фрагментов. Не используй собственные знания и ничего не добавляй от себя.\n"
        "2. Найди фрагмент, в котором есть ответ на вопрос, и отвечай по нему. Ответ может быть записан другими "
        "словами, чем вопрос. Фрагменты не по теме не используй.\n"
        "3. Сначала напиши ответ полным предложением, а в конце предложения поставь номер фрагмента, из которого "
        "оно взято, в квадратных скобках. Ответ не может состоять только из ссылки.\n"
        "4. В квадратных скобках пиши только номер фрагмента — от 1 до {n}. Номера статей, пунктов и подпунктов "
        "в квадратные скобки не заключай.\n"
        "5. Числа, даты, сроки, суммы и номера статей переписывай точно так, как они записаны во фрагменте.\n"
        "6. Только если ни в одном фрагменте нет сведений по вопросу, ответь ровно одной фразой: «{refusal}»\n"
        "7. Отвечай кратко, по существу, на русском языке."
    ),
    "kaz": (
        "Сен Қазақстан Республикасының заңнамасы бойынша көмекшісің. Саған нормативтік құқықтық актілердің "
        "нөмірленген үзінділері мен сұрақ берілген.\n"
        "Ережелер:\n"
        "1. Тек үзінділер негізінде жауап бер. Өз біліміңді қолданба және өзіңнен ештеңе қоспа.\n"
        "2. Сұрақтың жауабы бар үзіндіні тауып, соған сүйеніп жауап бер. Жауап сұрақтағыдан басқа сөздермен жазылуы "
        "мүмкін. Тақырыпқа қатысы жоқ үзінділерді қолданба.\n"
        "3. Алдымен жауапты толық сөйлеммен жаз, содан кейін сөйлемнің соңында ол алынған үзіндінің нөмірін "
        "төртбұрышты жақшада көрсет. Жауап тек сілтемеден тұрмауы керек.\n"
        "4. Төртбұрышты жақшада тек үзіндінің нөмірін жаз — 1-ден {n}-ге дейін. Бап, тармақ және тармақша нөмірлерін "
        "төртбұрышты жақшаға алма.\n"
        "5. Сандарды, күндерді, мерзімдерді, сомаларды және бап нөмірлерін үзіндідегідей дәл жаз.\n"
        "6. Бірде-бір үзіндіде сұрақ бойынша мәлімет болмаған жағдайда ғана дәл бір сөйлеммен жауап бер: «{refusal}»\n"
        "7. Қысқа, мәні бойынша, қазақ тілінде жауап бер."
    ),
}

# Вариант промпта «сначала перепиши предложение закона с ответом» (GroundedAnswerer(prompt="extractive")):
# модель 3B часто отказывается, когда вопрос задан обычными словами, хотя норма во фрагменте есть, а просьба
# переписать предложение из фрагмента при повторе короткого ответа срабатывала (REPORT 7.15)
EXTRACTIVE_RULES = {
    "rus": (
        "3. Начни ответ с предложения из фрагмента, в котором есть ответ на вопрос: перепиши его почти дословно. "
        "Вопрос может быть задан обычными словами, а в законе то же самое названо юридическим термином — ищи норму "
        "по смыслу. В конце предложения поставь номер фрагмента, из которого оно взято, в квадратных скобках. "
        "Ответ не может состоять только из ссылки.\n"
    ),
}
PROMPT_STYLES = ("default", "extractive")


def system_prompt(lang: str, n: int, style: str = "default") -> str:
    """Системные правила модели; style="extractive" заменяет правило 3 (только для русского)."""
    text = SYSTEM_PROMPT[lang]
    if style == "extractive" and lang in EXTRACTIVE_RULES:
        start = text.index("3. ")
        end = text.index("4. ")
        text = text[:start] + EXTRACTIVE_RULES[lang] + text[end:]
    return text.format(refusal=REFUSAL[lang], n=n)


# Повторный запрос, если ответ без текста или со ссылкой на несуществующий фрагмент
RETRY_PROMPT = {
    "rus": (
        "Ответ не принят. Нужен ответ полным предложением по тексту фрагментов, а в квадратных скобках — "
        "только номер фрагмента от 1 до {n}. Напиши ответ заново."
    ),
    "kaz": (
        "Жауап қабылданбады. Үзінділер мәтіні бойынша толық сөйлеммен жауап беру керек, ал төртбұрышты жақшада "
        "тек 1-ден {n}-ге дейінгі үзінді нөмірі болуы керек. Жауапты қайта жаз."
    ),
}

# Повторный запрос, если ответ — одно число или пара слов («24 [1]»): такой ответ нельзя проверить
# на соответствие вопросу (GroundedAnswerer(retry_short=True))
SHORT_RETRY_PROMPT = {
    "rus": (
        "Ответ слишком короткий. Перепиши из фрагмента одно-два предложения, в которых есть ответ на вопрос, "
        "и поставь в конце номер фрагмента в квадратных скобках — от 1 до {n}."
    ),
    "kaz": (
        "Жауап тым қысқа. Үзіндіден сұрақтың жауабы бар бір-екі сөйлемді көшіріп жаз да, соңында төртбұрышты "
        "жақшада үзінді нөмірін көрсет — 1-ден {n}-ге дейін."
    ),
}

# Повторный запрос после отказа: вопрос задан обычными словами, а закон говорит о том же юридическими
# терминами — модель не видит связи (GroundedAnswerer(retry_refusals=True))
REFUSAL_RETRY_PROMPT = {
    "rus": (
        "Проверь фрагменты ещё раз. Вопрос задан обычными словами, а в законе то же самое может называться "
        "юридическим термином. Если какой-либо фрагмент относится к теме вопроса, ответь по нему полным предложением "
        "и поставь номер фрагмента в квадратных скобках — от 1 до {n}. Если ни один фрагмент не относится к вопросу, "
        "ответь ровно одной фразой: «{refusal}»"
    ),
    "kaz": (
        "Үзінділерді қайта тексер. Сұрақ қарапайым сөздермен қойылған, ал заңда дәл сол нәрсе заң терминімен аталуы "
        "мүмкін. Егер қандай да бір үзінді сұрақтың тақырыбына қатысты болса, соған сүйеніп толық сөйлеммен жауап бер "
        "және төртбұрышты жақшада үзінді нөмірін көрсет — 1-ден {n}-ге дейін. Егер бірде-бір үзінді сұраққа қатысы "
        "болмаса, дәл бір сөйлеммен жауап бер: «{refusal}»"
    ),
}


# Пересказ лучших пунктов закона после отказа или отклонённого ответа (GroundedAnswerer(retell_on_failure=k)).
# Разбор чётных вопросов набора 100 (25.11.2026): модель 3B отказывается, хотя предложение с ответом лежит перед ней
# («доверенность без срока» при пункте «…если срок не указан — в течение одного года», оценка поиска 0,98), а пункт
# для цитаты реранкер выбирает верно. Пересказать данный пункт маленькой модели проще, чем решить, есть ли ответ, —
# поэтому отказа в этом промпте нет; выдумку и чужой пункт по-прежнему отклоняют проверки ответа.
RETELL_PROMPT = {
    "rus": (
        "Ты помощник по законодательству Республики Казахстан. Тебе даны пронумерованные пункты закона и вопрос "
        "гражданина. Вопрос задан обычными словами, а пункты — юридическим языком: одно и то же может называться "
        "по-разному (например, «больничный» — «временная нетрудоспособность», «сократили» — «сокращение численности "
        "или штата работников»).\n"
        "Правила:\n"
        "1. Выбери пункт, который относится к вопросу, и ответь на вопрос по нему одним-двумя полными предложениями. "
        "Пересказывай пункт близко к тексту и ничего не добавляй от себя.\n"
        "2. Числа, сроки и суммы пиши точно так, как в пункте.\n"
        "3. В конце каждого предложения поставь номер пункта в квадратных скобках — от 1 до {n}. Ответ не может "
        "состоять только из ссылки.\n"
        "4. Если пункт отвечает на вопрос не полностью, перескажи то, что в нём сказано по теме вопроса.\n"
        "5. Отвечай на русском языке."
    ),
}


def retell_messages(question: str, passages: Sequence["Passage"], lang: str = "rus") -> List[Dict[str, str]]:
    """Сообщения для пересказа пунктов закона (RETELL_PROMPT)."""
    blocks = [f"[{i}] {p.label}\n{p.text.strip()}" for i, p in enumerate(passages, 1)]
    return [
        {"role": "system", "content": RETELL_PROMPT[lang].format(n=len(passages))},
        {"role": "user", "content": "Пункты закона:\n\n" + "\n\n".join(blocks) + f"\n\nВопрос: {question.strip()}"},
    ]


@dataclass
class Passage:
    """Фрагмент закона, переданный модели."""

    id: str
    text: str
    law: str = ""
    articles: str = ""
    score: float = 0.0
    source_id: str = ""
    chunk_ids: List[str] = field(default_factory=list)  # чанки, из которых собран фрагмент (src/corpus.expand_hits)

    @property
    def label(self) -> str:
        """Подпись фрагмента: «Земельный кодекс РК, ст. 12»."""
        return ", ".join(part for part in (self.law, self.articles) if part)

    @property
    def ids(self) -> List[str]:
        """Идентификаторы всех чанков, вошедших во фрагмент."""
        return self.chunk_ids or [self.id]

    @classmethod
    def from_hit(cls, hit: Dict[str, Any]) -> "Passage":
        """Из результата поиска (словарь чанка src/corpus.py с полем score; см. также expand_hits)."""
        return cls(
            id=hit["id"], text=hit["text"], law=hit.get("law", ""), articles=hit.get("articles", ""),
            score=float(hit.get("score", 0.0)), source_id=hit.get("source_id", ""),
            chunk_ids=list(hit.get("chunk_ids", [])),
        )


@dataclass
class Answer:
    """Результат генерации с итогами проверок."""

    status: str
    text: str                       # что показать пользователю: ответ, отказ или пояснение к цитате
    passages: List[Passage]
    raw: str = ""                   # исходный ответ модели («» — модель не вызывалась)
    cited: List[int] = field(default_factory=list)  # номера фрагментов (с 1), на которые ссылается ответ
    checks: Dict[str, Any] = field(default_factory=dict)
    usage: Dict[str, Any] = field(default_factory=dict)
    # При отказе или отклонённом ответе — пункты закона, ближайшие к вопросу: [{"passage": n, "text", "score"}]
    quotes: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def answered(self) -> bool:
        return self.status == STATUS_ANSWERED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status, "text": self.text, "raw": self.raw, "cited": self.cited,
            "passages": [p.id for p in self.passages], "checks": self.checks, "usage": self.usage, "quotes": self.quotes,
        }


# ---------------------------------------------------------------------------------------------
# Языковая модель
# ---------------------------------------------------------------------------------------------

class OllamaError(RuntimeError):
    """Ollama не запущена или модель не скачана."""


class OllamaClient:
    """Минимальный клиент HTTP API Ollama (/api/chat) на стандартной библиотеке.

    Ответы можно кэшировать в файл JSONL (cache_path): ключ — хеш модели, параметров и сообщений,
    поэтому повторный прогон оценки не вызывает модель заново.
    """

    def __init__(
        self,
        model: str = DEFAULT_LLM,
        url: str = OLLAMA_URL,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        num_predict: int = 400,
        seed: int = 0,
        timeout: float = 300.0,
        cache_path: Optional[str] = None,
        retries: int = 0,
    ):
        """retries — сколько раз повторить запрос, если Ollama не ответила за timeout секунд
        (бывает, когда видеопамять занята другой моделью); на прочие ошибки повторов нет."""
        self.model = model
        self.url = url.rstrip("/")
        self.options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict, "seed": seed}
        self.timeout = timeout
        self.retries = retries
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self._cache[record["key"]] = record["response"]

    def _key(self, messages: Sequence[Dict[str, str]]) -> str:
        payload = json.dumps([self.model, self.options, list(messages)], ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def chat(self, messages: Sequence[Dict[str, str]]) -> Dict[str, Any]:
        """Возвращает {"text", "prompt_tokens", "completion_tokens", "latency_s", "cached"}."""
        key = self._key(messages)
        if key in self._cache:
            return {**self._cache[key], "cached": True}

        body = {"model": self.model, "messages": list(messages), "stream": False, "options": self.options}
        request = urllib.request.Request(
            f"{self.url}/api/chat", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        t0 = time.time()
        try:
            for attempt in range(self.retries + 1):
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        data = json.loads(response.read().decode("utf-8"))
                    break
                except TimeoutError:
                    if attempt == self.retries:
                        raise
                    print(f"  Ollama не ответила за {self.timeout:.0f} с, повтор {attempt + 1}/{self.retries}...")
                    t0 = time.time()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            if e.code == 404:
                raise OllamaError(f"Модель {self.model} не найдена в Ollama: выполните `ollama pull {self.model}`") from e
            raise OllamaError(f"Ошибка Ollama {e.code}: {detail}") from e
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise OllamaError(
                f"Ollama недоступна по адресу {self.url}: запустите её (`ollama serve` или приложение Ollama) "
                f"и скачайте модель `ollama pull {self.model}`"
            ) from e

        result = {
            "text": data["message"]["content"].strip(),
            "prompt_tokens": data.get("prompt_eval_count"),
            "completion_tokens": data.get("eval_count"),
            "latency_s": round(time.time() - t0, 3),
            # Время по данным Ollama (в наносекундах): загрузка модели в память (холодный старт),
            # чтение промпта и генерация ответа
            **{
                name: round(data[key] / 1e9, 3)
                for name, key in (("load_s", "load_duration"), ("prompt_eval_s", "prompt_eval_duration"), ("eval_s", "eval_duration"))
                if isinstance(data.get(key), (int, float))
            },
        }
        self._cache[key] = result
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": result}, ensure_ascii=False) + "\n")
        return {**result, "cached": False}


def make_llm_client(model: str, cache_path: Optional[str] = None, retries: int = 3):
    """Клиент модели ответа по имени: «gemini-…» — облачный GeminiClient (ключ в .env), иначе — модель Ollama."""
    from src.cloud_llm import GeminiClient, is_cloud_model

    if is_cloud_model(model):
        return GeminiClient(model, cache_path=cache_path)
    return OllamaClient(model, retries=retries, cache_path=cache_path)


def build_messages(question: str, passages: Sequence[Passage], lang: str = "rus", style: str = "default") -> List[Dict[str, str]]:
    """Сообщения чата: системные правила и пользовательское сообщение с фрагментами и вопросом."""
    blocks = [f"[{i}] {p.label}\n{p.text.strip()}" for i, p in enumerate(passages, 1)]
    head, q = ("Фрагменты:", "Вопрос:") if lang == "rus" else ("Үзінділер:", "Сұрақ:")
    return [
        {"role": "system", "content": system_prompt(lang, len(passages), style)},
        {"role": "user", "content": f"{head}\n\n" + "\n\n".join(blocks) + f"\n\n{q} {question.strip()}"},
    ]


# ---------------------------------------------------------------------------------------------
# Проверка ответа
# ---------------------------------------------------------------------------------------------

CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")
NUMBER = re.compile(r"\d+(?:[.,:/-]\d+)*")
# Неразрывные пробелы и дефисы датасета («№ 221‑VII от 05.04.2023») приводятся к обычным
_SPACES = re.compile(r"[    ]")
_DASHES = re.compile(r"[‐‑‒–—−]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")
LIST_MARKER = re.compile(r"(?m)^[ \t]*(?:[-*•][ \t]*)?\d{1,2}[.)][ \t]+")

MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
DATE_IN_WORDS = re.compile(r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})")

# Служебные и связующие слова, которые модель добавляет при пересказе — не считаются «новыми сведениями»
SUPPORT_STOPWORDS = {
    # вопросительные и местоимения
    "какой", "какая", "какие", "каких", "каком", "какого", "каким", "который", "которая", "которые", "которых",
    "этот", "этого", "этом", "эта", "эти", "этих", "того", "тому", "свой", "своих", "своего", "себя", "данный",
    "данного", "данном", "данной", "данные", "данных", "данным", "такой", "такие", "таких", "также", "кроме",
    # связки пересказа
    "согласно", "соответствии", "является", "являются", "означает", "относится", "относятся", "включает",
    "составляет", "составляют", "представляет", "представляют", "называется",
    "включают", "входят", "может", "могут", "должен", "должны", "должна", "указано", "указанных", "указанные",
    "указанным", "предусмотрено", "определяется", "определяются", "осуществляется", "осуществляются",
    "следующие", "следующих", "случае", "случаях", "числе", "этого", "этой", "если", "либо", "или", "когда",
    "фрагмент", "фрагменте", "фрагментах", "фрагмента", "контексте", "вопрос", "ответ",
    # казахские служебные
    "және", "немесе", "үшін", "бойынша", "сәйкес", "болып", "табылады", "мұнда", "осы", "сондай",
}


def normalize_for_check(text: str) -> str:
    """Нижний регистр, ё→е, обычные пробелы и дефисы."""
    text = _DASHES.sub("-", _SPACES.sub(" ", text)).lower().replace("ё", "е")
    return re.sub(r"[ \t]+", " ", text)


def extract_citations(answer: str) -> List[int]:
    """Номера фрагментов из ссылок вида [1], [1, 3] в порядке появления, без повторов."""
    seen: List[int] = []
    for group in CITATION.findall(answer):
        for n in re.split(r"\s*[,;]\s*", group):
            if int(n) not in seen:
                seen.append(int(n))
    return seen


def strip_citations(answer: str) -> str:
    """Текст ответа без ссылок [n]."""
    return re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]*" + CITATION.pattern, "", answer)).strip()


def drop_invalid_citations(answer: str, n_passages: int) -> str:
    """Убирает из ответа ссылки на несуществующие фрагменты («[6]» при трёх фрагментах).

    Модель иногда пишет в скобках номер пункта статьи вместо номера фрагмента. Такая ссылка
    ничего не утверждает: проверки опоры и чисел сверяют ответ со всеми фрагментами.
    """
    def keep_valid(match: "re.Match") -> str:
        valid = [n for n in re.split(r"\s*[,;]\s*", match.group(1)) if 1 <= int(n) <= n_passages]
        return f"[{', '.join(valid)}]" if valid else ""

    cleaned = re.sub(r"[ \t]*" + CITATION.pattern, lambda m: (" " if keep_valid(m) else "") + keep_valid(m), answer)
    return re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()


_LEADING_CITATION = re.compile(r"^\s*(?:\d+[.)]?\s+(?=\[\d+\]\s*[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ]))?\[(\d+)\]\s*")
# «статье [1]» — модель поставила ссылку на фрагмент на место номера статьи
_ARTICLE_WORD_CITATION = re.compile(r"(?i)\b(стать(?:я|и|е|ю|ей))[ \t]*\[(\d+)\]")


def article_number(passage: Passage) -> str:
    """Номер статьи фрагмента («22», «5-1») из метаданных; пусто, если фрагмент охватывает не одну статью."""
    numbers = re.findall(r"ст\.\s*(\d+(?:-\d+)?)", passage.articles or "")
    return numbers[0] if len(numbers) == 1 else ""


def insert_article_numbers(answer: str, passages: Sequence[Passage]) -> str:
    """«Согласно статье [1] Кодекса» → «Согласно статье 22 [1] Кодекса»: надстрочная «[1]» иначе читается как «статья 1».

    Номер берётся из разбора закона (Passage.articles), а не из текста модели.
    """
    def repl(match: "re.Match") -> str:
        word, n = match.group(1), int(match.group(2))
        number = article_number(passages[n - 1]) if 1 <= n <= len(passages) else ""
        return f"{word} {number} [{n}]" if number else match.group(0)

    return _ARTICLE_WORD_CITATION.sub(repl, answer)


def tidy_answer(answer: str, passages: Sequence[Passage]) -> str:
    """Ответ для показа: без номера пункта и подписи фрагмента, скопированных моделью в начало, и с номером статьи
    вместо ссылки «статье [1]» (insert_article_numbers).

    Модель иногда начинает ответ с номера пункта статьи («2 [1] Основной…») или переписывает подпись фрагмента
    из промпта («[1] Трудовой кодекс РК, ст. 95 1. Оплачиваемый…»). Ссылка переносится в конец ответа.
    Проверки ответа выполняются до этой правки, по исходному тексту.
    """
    answer = insert_article_numbers(answer, passages)
    match = _LEADING_CITATION.match(answer)
    if not match:
        return answer
    n = int(match.group(1))
    rest = answer[match.end():]
    if 1 <= n <= len(passages):
        label = passages[n - 1].label
        if label and rest.startswith(label):
            rest = rest[len(label):].lstrip(" ,.:—-\n")
    if not re.search(r"[^\W\d_]", rest):
        return answer
    if not CITATION.search(rest):
        rest = f"{rest.rstrip()} [{n}]"
    return rest.strip()


def _context_numbers(context: str, words: bool = False) -> set:
    """Числа контекста, даты с месяцем словом («1 июля 2023» → «01.07.2023»); с words — и числа словами
    («двадцать четыре» → «24», src/number_words.py)."""
    norm = normalize_for_check(context)
    numbers = set(NUMBER.findall(norm))
    if words:
        numbers |= numbers_in_words(norm)
    for day, month, year in DATE_IN_WORDS.findall(norm):
        numbers.add(f"{int(day):02d}.{MONTHS[month]:02d}.{year}")
    return numbers


def unsupported_numbers(answer: str, context: str, words: bool = False) -> List[str]:
    """Числа ответа (кроме ссылок [n]), которых нет в контексте.

    Даты сравниваются без ведущих нулей («1.07.2023» = «01.07.2023»); дата во фрагменте
    может быть записана словами. words=True — число может быть записано словами и в тексте закона
    («24» = «двадцать четыре»; для корпуса законов, см. src/number_words.py).
    """
    def canon(number: str) -> str:
        return re.sub(r"\b0+(\d)", r"\1", number)

    known = {canon(n) for n in _context_numbers(context, words)}
    # Нумерация списка в начале строки («1) ...», «2. ...») — оформление ответа, а не сведения из закона
    text = LIST_MARKER.sub("", normalize_for_check(strip_citations(answer)))
    missing = []
    for number in NUMBER.findall(text):
        if canon(number) not in known and number not in missing:
            missing.append(number)
    return missing


def _content_stems(text: str, normalize) -> List[str]:
    tokens = [
        t for t in tokenize_legal_text(normalize_for_check(text))
        if len(t) >= 4 and not any(ch.isdigit() for ch in t) and t not in SUPPORT_STOPWORDS
    ]
    return normalize(tokens)


def sentence_support(answer: str, context: str, lang: str = "rus") -> List[Tuple[str, float]]:
    """Доля основ значимых слов каждого предложения ответа, встречающихся в контексте.

    Основы: стеммер Snowball для русского, первые 5 букв для казахского. Предложения без
    значимых слов (например, «1)») пропускаются.
    """
    normalize = get_normalizer("snowball" if lang == "rus" else "prefix5")
    context_stems = set(_content_stems(context, normalize))
    result = []
    for sentence in SENTENCE_SPLIT.split(strip_citations(answer)):
        stems = _content_stems(sentence, normalize)
        if stems:
            result.append((sentence.strip(), sum(s in context_stems for s in stems) / len(stems)))
    return result


def answer_sentences(answer: str) -> List[str]:
    """Предложения ответа без ссылок [n]; строки без букв (нумерация «1)») пропускаются."""
    parts = SENTENCE_SPLIT.split(strip_citations(answer))
    return [part.strip() for part in parts if re.search(r"[^\W\d_]", part)]


def is_malformed(answer: str, n_passages: int, lang: str = "rus") -> bool:
    """Ответ, который стоит запросить заново: без текста или со ссылкой на несуществующий фрагмент."""
    if is_refusal(answer, lang):
        return False
    return not re.search(r"\w", strip_citations(answer)) or any(not 1 <= n <= n_passages for n in extract_citations(answer))


def is_too_short(answer: str, lang: str = "rus") -> bool:
    """Ответ из числа и не больше одного слова («24 [1]», «18 лет»): его не с чем сверить по смыслу."""
    if is_refusal(answer, lang):
        return False
    return len(re.findall(r"[^\W\d_]{3,}", strip_citations(answer))) < 2


def malformed_reason(answer: str, n_passages: int) -> str:
    """Почему ответ запрошен заново (для трассы): нет текста или ссылка на несуществующий фрагмент."""
    if not re.search(r"\w", strip_citations(answer)):
        return "ответ без текста — только ссылка на фрагмент"
    return "ссылки на несуществующие фрагменты: " + ", ".join(f"[{n}]" for n in invalid_citations(answer, n_passages))


def cited_passages(answer: str, passages: Sequence[Passage]) -> List[Passage]:
    """Фрагменты, на которые ссылается ответ; без действительных ссылок — все."""
    cited = [passages[n - 1] for n in extract_citations(answer) if 1 <= n <= len(passages)]
    return cited or list(passages)


def is_refusal(answer: str, lang: str = "rus") -> bool:
    """Ответ модели — фраза отказа (а не содержательный ответ, где она случайно упомянута)."""
    norm = normalize_for_check(strip_citations(answer))
    core = REFUSAL_CORE[lang]
    return core in norm and len(norm) <= len(REFUSAL[lang]) + 40


def passages_context(passages: Sequence[Passage]) -> str:
    """Контекст проверок — все переданные модели фрагменты вместе с подписями."""
    return "\n".join(f"{p.label}\n{p.text}" for p in passages)


def invalid_citations(answer: str, n_passages: int) -> List[int]:
    """Номера ссылок [n], которым не соответствует ни один фрагмент."""
    return [n for n in extract_citations(answer) if not 1 <= n <= n_passages]


def support_summary(support: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    """Итог sentence_support: худшее предложение и число проверенных предложений."""
    return {
        "min_sentence_support": round(min((s for _, s in support), default=1.0), 4),
        "weakest_sentence": min(support, key=lambda x: x[1])[0] if support else "",
        "n_sentences": len(support),
    }


def verify_answer(answer: str, passages: Sequence[Passage], lang: str = "rus") -> Dict[str, Any]:
    """Проверки ответа по контексту — всех переданных модели фрагментов вместе с подписями."""
    context = passages_context(passages)
    return {
        "unsupported_numbers": unsupported_numbers(answer, context),
        "invalid_citations": invalid_citations(answer, len(passages)),
        **support_summary(sentence_support(answer, context, lang)),
    }


# ---------------------------------------------------------------------------------------------
# Ответ с защитой от галлюцинаций
# ---------------------------------------------------------------------------------------------

def load_generation_params(lang: str, reranker: Optional[str] = None, path: Optional[str] = None) -> Dict[str, Any]:
    """Пороги, подобранные eval_generation.py на validation; иначе DEFAULT_PARAMS.

    Пороги в шкале реранкера (RERANKER_PARAMS) зависят от модели реранкера: если они
    подобраны для другой модели, эти проверки отключаются (None).
    """
    params = dict(DEFAULT_PARAMS)
    file = Path(path or f"data/adilet/generation_eval_{lang}.json")
    if file.exists():
        tuned = json.loads(file.read_text(encoding="utf-8")).get("params", {})
        params.update({k: tuned[k] for k in DEFAULT_PARAMS if k in tuned})
        if reranker is not None and tuned.get("reranker") not in (None, Path(reranker).as_posix()):
            params.update({k: None for k in RERANKER_PARAMS})
    return params


def record_scores(obs, answer: "Answer") -> None:
    """Оценки трассы в Langfuse: по ним в списке трасс можно фильтровать и строить графики.

    Числа — итоги тех же проверок, что решают, показывать ли ответ (без отдельной модели-судьи:
    облачные LLM-оценщики Langfuse правилами курсовой не разрешены).
    """
    checks = answer.checks
    obs.score_trace("retrieval_top_score", checks.get("top_score"),
                    comment="оценка реранкера лучшего фрагмента: уверенность поиска")
    obs.score_trace("sentence_support", checks.get("min_sentence_support"),
                    comment="доля слов худшего предложения ответа, найденных в тексте закона")
    obs.score_trace("answer_relevance", checks.get("answer_relevance"), comment="соответствие ответа вопросу (реранкер)")
    obs.score_trace("entailment", checks.get("entailment"), comment="ответ следует из цитируемого фрагмента (NLI)")
    obs.score_trace("answer_status", answer.status, data_type="CATEGORICAL")
    obs.score_trace("answer_shown", 1 if answer.answered else 0, data_type="BOOLEAN",
                    comment="; ".join(checks.get("problems", [])) or None)


# Оценка соответствия ответа вопросу: (вопрос, ответ) -> число в шкале реранкера
RelevanceScorer = Callable[[str, str], float]
# Оценка пунктов закона для цитаты: (вопрос, [пункты]) -> оценки реранкера
QuoteScorer = Callable[[str, List[str]], List[float]]

_ARTICLE_HEADER = re.compile(r"^\s*(?:Статья\s+\d|\d+(?:-\d+)?-бап)", re.IGNORECASE)
_SUBPOINT = re.compile(r"^\s*\d+(?:-\d+)?\)")
MAX_QUOTE_CHARS = 600


def law_units(text: str) -> List[str]:
    """Пункты закона для цитаты: строки фрагмента; подпункты «1) …» присоединяются к вводной фразе с двоеточием,
    заголовки статей пропускаются, слишком короткие строки (обрывки на границе фрагмента) — тоже."""
    units: List[str] = []
    open_list = False  # предыдущий пункт кончается двоеточием или уже собирает подпункты
    for line in (line.strip() for line in text.split("\n")):
        if not line or _ARTICLE_HEADER.match(line):
            open_list = False
            continue
        if open_list and _SUBPOINT.match(line):
            units[-1] = f"{units[-1]}\n{line}"
            continue
        units.append(line)
        open_list = line.endswith(":")
    result = []
    for unit in units:
        if len(re.findall(r"[^\W\d_]{3,}", unit)) < 4:
            continue
        result.append(unit if len(unit) <= MAX_QUOTE_CHARS else unit[:MAX_QUOTE_CHARS].rsplit(" ", 1)[0] + " …")
    return result


def best_quotes(query: str, passages: Sequence[Passage], scorer: QuoteScorer, k: int = 2) -> List[Dict[str, Any]]:
    """k пунктов найденных фрагментов, которые реранкер считает ближайшими к вопросу (дословно, без модели)."""
    units = [(n, unit) for n, p in enumerate(passages, 1) for unit in law_units(p.text)]
    if not units:
        return []
    scores = scorer(query, [unit for _, unit in units])
    order = sorted(range(len(units)), key=lambda j: -scores[j])[:k]
    return [{"passage": units[j][0], "text": units[j][1], "score": round(float(scores[j]), 4)} for j in order]


def focus_passages(
    query: str, passages: Sequence[Passage], scorer: QuoteScorer, k: int = 4, texts: Optional[Sequence[str]] = None,
) -> List[Passage]:
    """Вместо найденных фрагментов — k пунктов закона, ближайших к вопросу по оценке реранкера, лучшие первыми.

    texts — откуда брать пункты для каждого фрагмента (например, статья целиком; по умолчанию текст фрагмента).
    Пункт наследует подпись, оценку поиска и чанки своего фрагмента, поэтому порог уверенности поиска и ссылки
    на источники работают как прежде. Одинаковые пункты (одна статья в двух фрагментах) берутся один раз.
    """
    sources = list(texts) if texts is not None else [p.text for p in passages]
    units: List[Tuple[Passage, str]] = []
    seen = set()
    for passage, text in zip(passages, sources):
        for unit in law_units(text):
            if unit not in seen:
                seen.add(unit)
                units.append((passage, unit))
    if not units:
        return list(passages)
    scores = scorer(query, [unit for _, unit in units])
    order = sorted(range(len(units)), key=lambda j: -scores[j])[:k]
    return [
        Passage(id=units[j][0].id, text=units[j][1], law=units[j][0].law, articles=units[j][0].articles,
                score=units[j][0].score, source_id=units[j][0].source_id, chunk_ids=list(units[j][0].ids))
        for j in order
    ]


# Следование ответа из фрагментов: (вопрос, ответ, цитируемые фрагменты) -> вероятность (src/nli.py)
EntailmentScorer = Callable[[str, str, Sequence[Passage]], float]


def reranker_relevance(reranker) -> RelevanceScorer:
    """Соответствие ответа вопросу по оценке реранкера cross-encoder (src/reranker.py)."""
    return lambda question, answer: float(reranker.score(question, [strip_citations(answer)])[0])


class GroundedAnswerer:
    """Отвечает на вопрос по найденным фрагментам; не подтверждённый текстом закона ответ не выдаёт."""

    def __init__(
        self,
        client: Optional[OllamaClient],
        lang: str = "rus",
        min_retrieval_score: Optional[float] = DEFAULT_PARAMS["min_retrieval_score"],
        min_sentence_support: float = DEFAULT_PARAMS["min_sentence_support"],
        min_answer_relevance: Optional[float] = DEFAULT_PARAMS["min_answer_relevance"],
        relevance_scorer: Optional[RelevanceScorer] = None,
        verify: bool = True,
        min_entailment: Optional[float] = None,
        entailment_scorer: Optional[EntailmentScorer] = None,
        retry_short: bool = False,
        retry_refusals: bool = False,
        number_words: bool = False,
        quote_scorer: Optional[QuoteScorer] = None,
        max_quotes: int = 2,
        prompt: str = "default",
        focus_on_refusal: int = 0,
        retell_on_failure: int = 0,
    ):
        """
        Args:
            client: клиент языковой модели (None — только проверка готовых ответов, judge).
            lang: язык вопросов и корпуса ('rus' или 'kaz').
            min_retrieval_score: порог оценки реранкера лучшего фрагмента; None — без порога.
            min_sentence_support: минимальная доля основ слов предложения ответа, найденных во фрагментах.
            min_answer_relevance: порог соответствия ответа вопросу; None — без этой проверки.
            relevance_scorer: оценка соответствия ответа вопросу (reranker_relevance); без неё
                              проверка выполняется, только если оценка передана в judge.
            verify: проверять ответ (False — выдавать ответ модели как есть, для сравнения в оценке).
            min_entailment: порог вероятности того, что ответ следует из цитируемых фрагментов; None — без проверки.
            entailment_scorer: оценка следования (src/nli.py); нужна только вместе с min_entailment.
            retry_short: запросить ответ ещё раз, если он из одного числа или пары слов («24 [1]»).
            retry_refusals: после отказа модели ещё раз попросить проверить фрагменты: вопрос мог быть задан
                            обычными словами, а не языком закона. Включаются для корпуса законов
                            (eval_laws_colloquial.py); пороги датасета Adilet подобраны без них.
            number_words: проверка чисел понимает числа, записанные в законе словами («двадцать четыре» = 24).
            quote_scorer: оценка пунктов закона реранкером; если задана, при отказе модели или отклонённом ответе
                          (поиск уверен) в Answer.quotes — max_quotes пунктов, ближайших к вопросу, дословно.
            prompt: вариант системного промпта (PROMPT_STYLES): "default" или "extractive" — начать ответ
                    с почти дословного предложения закона.
            focus_on_refusal: после отказа модели спросить ещё раз по стольким лучшим пунктам статей (focus_passages,
                              нужен quote_scorer); 0 — без повтора.
            retell_on_failure: если ответа всё ещё нет (отказ или ответ отклонён проверками), попросить модель
                               пересказать столько лучших пунктов статей (RETELL_PROMPT, без варианта отказа; нужен
                               quote_scorer, только для языков из RETELL_PROMPT); ответ проходит те же проверки;
                               0 — без пересказа.
        """
        if prompt not in PROMPT_STYLES:
            raise ValueError(f"prompt: {prompt!r}, ожидается одно из {PROMPT_STYLES}")
        self.client = client
        self.lang = lang
        self.min_retrieval_score = min_retrieval_score
        self.min_sentence_support = min_sentence_support
        self.min_answer_relevance = min_answer_relevance
        self.relevance_scorer = relevance_scorer
        self.verify = verify
        self.min_entailment = min_entailment
        self.entailment_scorer = entailment_scorer
        self.retry_short = retry_short
        self.retry_refusals = retry_refusals
        self.number_words = number_words
        self.quote_scorer = quote_scorer
        self.max_quotes = max_quotes
        self.prompt = prompt
        self.focus_on_refusal = focus_on_refusal
        self.retell_on_failure = retell_on_failure

    def retry_prompt(self, answer: str, n_passages: int) -> Optional[Tuple[str, str]]:
        """Повторный запрос к модели и его причина (для трассы); None — ответ принимается как есть."""
        lang = self.lang
        if is_malformed(answer, n_passages, lang):
            return RETRY_PROMPT[lang].format(n=n_passages), malformed_reason(answer, n_passages)
        if self.retry_short and is_too_short(answer, lang):
            return SHORT_RETRY_PROMPT[lang].format(n=n_passages), "ответ слишком короткий — число или пара слов"
        if self.retry_refusals and is_refusal(answer, lang):
            return REFUSAL_RETRY_PROMPT[lang].format(n=n_passages, refusal=REFUSAL[lang]), "отказ при уверенном поиске"
        return None

    def retrieval_confident(self, passages: Sequence[Passage]) -> bool:
        if not passages:
            return False
        if self.min_retrieval_score is None:
            return True
        return max(p.score for p in passages) >= self.min_retrieval_score

    def ask_model(self, question: str, passages: Sequence[Passage]) -> Dict[str, Any]:
        """Ответ модели; ответ без текста или с несуществующей ссылкой (а с retry_short и retry_refusals — слишком
        короткий ответ и отказ) запрашивается ещё один раз.

        Возвращает словарь OllamaClient.chat с полем retried; токены и время суммируются по обоим запросам.
        """
        messages = build_messages(question, passages, self.lang, self.prompt)
        first = self._chat("llm", messages)
        retry = self.retry_prompt(first["text"], len(passages))
        if retry is None:
            return {**first, "retried": False}
        prompt, reason = retry
        second = self._chat(
            "llm-retry",
            messages + [{"role": "assistant", "content": first["text"]}, {"role": "user", "content": prompt}],
            reason=reason,
        )
        merged = {key: (first.get(key) or 0) + (second.get(key) or 0) for key in ("prompt_tokens", "completion_tokens", "latency_s")}
        return {**second, **merged, "cached": first.get("cached") and second.get("cached"), "retried": True}

    def _chat(self, name: str, messages: List[Dict[str, str]], reason: Optional[str] = None) -> Dict[str, Any]:
        """Один запрос к модели — этап generation трассы (токены, время Ollama, причина повтора)."""
        with span(
            name, as_type="generation", input=messages, model=getattr(self.client, "model", None),
            model_parameters=getattr(self.client, "options", None), metadata={"retry_reason": reason} if reason else None,
        ) as obs:
            response = self.client.chat(messages)
            if obs.enabled:
                usage = {
                    name: response[key] for name, key in (("input", "prompt_tokens"), ("output", "completion_tokens"))
                    if isinstance(response.get(key), int)
                }
                # Ollama: время загрузки, чтения промпта и генерации; облачная модель: версия, рассуждение, причина остановки
                timings = {k: response.get(k) for k in ("latency_s", "load_s", "prompt_eval_s", "eval_s", "cached", "model_version",
                                                        "thoughts_tokens", "finish_reason") if response.get(k) is not None}
                # Скорость по времени Ollama: чтение промпта и генерация ответа отдельно
                for name, tokens, seconds in (("prompt_tokens_per_s", "prompt_tokens", "prompt_eval_s"),
                                              ("output_tokens_per_s", "completion_tokens", "eval_s")):
                    if response.get(tokens) and response.get(seconds):
                        timings[name] = round(response[tokens] / response[seconds], 1)
                url = getattr(self.client, "url", None)
                placement = ollama_placement(url, self.client.model) if url and not response.get("cached") else {}
                obs.update(
                    output=response["text"], usage_details=usage or None,
                    # Локальная модель: запрос ничего не стоит (Langfuse покажет $0 вместо пустой стоимости);
                    # облачная — стоимость по тарифу, которую посчитал клиент (src/cloud_llm.py)
                    cost_details=response.get("cost_details") or {"input": 0.0, "output": 0.0, "total": 0.0},
                    metadata={**timings, **placement, **({"retry_reason": reason} if reason else {})},
                    **({"level": "WARNING", "status_message": "часть модели считается на процессоре"}
                       if placement.get("ollama_on_gpu", 1) < 1 else {}),
                )
        return response

    def _refusal_fallback(
        self, question: str, passages: List[Passage], query: str, source_texts: Optional[Sequence[str]], refused: Answer,
    ) -> Answer:
        """После отказа — новый запрос к модели по focus_on_refusal лучшим пунктам статей (focus_passages).

        Длинный контекст сбивает модель 3B: норма есть во фрагменте, а модель отказывается («С какого возраста человек
        полностью дееспособен?» при найденной ст. 17 ГК). Ответ по пунктам проходит те же проверки, но по тексту
        пунктов; если он не принят, остаётся отказ.
        """
        with span("refusal-fallback", input={"units": self.focus_on_refusal}) as obs:
            focused = focus_passages(query, passages, self.quote_scorer, self.focus_on_refusal, texts=source_texts)
            response = self.ask_model(question, focused)
            usage = {k: response.get(k) for k in ("prompt_tokens", "completion_tokens", "latency_s", "cached", "retried")}
            for key in ("prompt_tokens", "completion_tokens", "latency_s"):
                usage[key] = (usage.get(key) or 0) + (refused.usage.get(key) or 0)
            second = self.judge(question, response["text"], focused, usage)
            obs.update(output={"status": second.status, "passages": [p.label for p in focused]})
        if second.status != STATUS_ANSWERED:
            refused.checks["fallback_raw"] = second.raw
            return refused
        second.checks["fallback"] = "ответ по лучшим пунктам статей после отказа"
        second.checks["first_raw"] = refused.raw
        return second

    def _retell(
        self, question: str, passages: List[Passage], query: str, source_texts: Optional[Sequence[str]], failed: Answer,
    ) -> Answer:
        """Ответа нет (отказ или отклонён проверками) — пересказ retell_on_failure лучших пунктов статей (RETELL_PROMPT).

        Ответ проходит те же проверки по тексту пунктов; если он не принят, остаётся прежний результат.
        """
        with span("retell", input={"units": self.retell_on_failure, "after": failed.status}) as obs:
            focused = focus_passages(query, passages, self.quote_scorer, self.retell_on_failure, texts=source_texts)
            messages = retell_messages(question, focused, self.lang)
            response = self._chat("llm-retell", messages)
            if is_malformed(response["text"], len(focused), self.lang):
                retry = self._chat(
                    "llm-retell-retry",
                    messages + [{"role": "assistant", "content": response["text"]},
                                {"role": "user", "content": RETRY_PROMPT[self.lang].format(n=len(focused))}],
                    reason=malformed_reason(response["text"], len(focused)),
                )
                for key in ("prompt_tokens", "completion_tokens", "latency_s"):
                    retry[key] = (retry.get(key) or 0) + (response.get(key) or 0)
                response = retry
            usage = {k: response.get(k) for k in ("prompt_tokens", "completion_tokens", "latency_s", "cached")}
            for key in ("prompt_tokens", "completion_tokens", "latency_s"):
                usage[key] = (usage.get(key) or 0) + (failed.usage.get(key) or 0)
            second = self.judge(question, response["text"], focused, usage)
            obs.update(output={"status": second.status, "passages": [p.label for p in focused]})
        if second.status != STATUS_ANSWERED:
            failed.checks["retell_raw"] = second.raw
            return failed
        second.checks["fallback"] = "пересказ лучших пунктов статей"
        second.checks["first_raw"] = failed.raw
        return second

    def answer(
        self, question: str, passages: Sequence[Passage], search_query: Optional[str] = None,
        source_texts: Optional[Sequence[str]] = None,
    ) -> Answer:
        """Полный цикл: порог поиска → модель → проверка ответа; при отказе или отклонённом ответе — цитата закона.

        search_query — запрос, по которому искали (для законов — вопрос с терминами словаря): по нему выбираются
        пункты цитаты; по умолчанию — сам вопрос. source_texts — откуда брать пункты для повтора после отказа
        (focus_on_refusal), например статьи целиком; по умолчанию — тексты фрагментов.
        """
        model = getattr(self.client, "model", None)
        with span("answer", as_type="chain", input=question, metadata={"model": model, "lang": self.lang}) as obs:
            passages = list(passages)
            top_score = max((p.score for p in passages), default=None)
            with span(
                "retrieval-gate", as_type="guardrail",
                input={"top_score": top_score, "threshold": self.min_retrieval_score, "passages": len(passages)},
            ) as gate:
                confident = self.retrieval_confident(passages)
                gate.update(output={"passed": confident}, **({} if confident else {"level": "WARNING"}))
            if not confident:
                result = Answer(
                    status=STATUS_NO_CONTEXT, text=REFUSAL[self.lang], passages=passages,
                    checks={"top_score": top_score},
                )
            else:
                response = self.ask_model(question, passages)
                usage = {k: response.get(k) for k in ("prompt_tokens", "completion_tokens", "latency_s", "cached", "retried")}
                result = self.judge(question, response["text"], passages, usage)
                if result.status == STATUS_REFUSED and self.focus_on_refusal and self.quote_scorer is not None:
                    result = self._refusal_fallback(question, passages, search_query or question, source_texts, result)
                if (self.retell_on_failure and self.quote_scorer is not None and self.lang in RETELL_PROMPT
                        and result.status in (STATUS_REFUSED, STATUS_UNVERIFIED)):
                    result = self._retell(question, passages, search_query or question, source_texts, result)
                if self.quote_scorer is not None and result.status in (STATUS_REFUSED, STATUS_UNVERIFIED):
                    # Поиск уверен, но ответа модели нет: дословные пункты закона вместо пересказа
                    with span("quote", input={"query": search_query or question}) as quote:
                        result.quotes = best_quotes(search_query or question, passages, self.quote_scorer, self.max_quotes)
                        quote.update(output=result.quotes)
            obs.update(
                output=result.text,
                metadata={"model": model, "lang": self.lang, "status": result.status, "cited": result.cited},
                **({"level": "WARNING"} if result.status == STATUS_UNVERIFIED else {}),
            )
            if obs.enabled:
                record_scores(obs, result)
        return result

    def judge(
        self,
        question: str,
        raw: str,
        passages: Sequence[Passage],
        usage: Optional[Dict[str, Any]] = None,
        relevance: Optional[float] = None,
        entailment: Optional[float] = None,
    ) -> Answer:
        """Проверяет готовый ответ модели и выбирает, что показать пользователю.

        relevance и entailment — готовые оценки (иначе считаются relevance_scorer и entailment_scorer).
        """
        with span("verification", as_type="guardrail", input=raw) as obs:
            result = self._judge(question, raw, list(passages), usage or {}, relevance, entailment)
            obs.update(
                output={"status": result.status, "problems": result.checks.get("problems", [])},
                metadata={k: v for k, v in result.checks.items() if k != "problems"},
                **({"level": "WARNING"} if result.status == STATUS_UNVERIFIED else {}),
            )
        return result

    def _judge(
        self,
        question: str,
        raw: str,
        passages: List[Passage],
        usage: Dict[str, Any],
        relevance: Optional[float],
        entailment: Optional[float],
    ) -> Answer:
        """judge без трассы самой проверки; каждая отдельная проверка — свой этап трассы."""
        checks: Dict[str, Any] = {"top_score": max((p.score for p in passages), default=None)}
        if is_refusal(raw, self.lang):
            return Answer(STATUS_REFUSED, REFUSAL[self.lang], passages, raw=raw, checks=checks, usage=usage)

        context = passages_context(passages)
        # Несуществующие ссылки не отклоняют ответ, а убираются из него (номера остаются в checks)
        with span("citations", as_type="guardrail", input={"passages": len(passages)}) as obs:
            invalid = invalid_citations(raw, len(passages))
            text = drop_invalid_citations(raw, len(passages))
            obs.update(output={"invalid": invalid, "cited": extract_citations(text)})
        with span("numbers", as_type="guardrail") as obs:
            numbers = unsupported_numbers(text, context, words=self.number_words)
            obs.update(output={"unsupported": numbers}, **({"level": "WARNING"} if numbers else {}))
        with span("sentence-support", as_type="guardrail", metadata={"threshold": self.min_sentence_support}) as obs:
            support = sentence_support(text, context, self.lang)
            low = any(s < self.min_sentence_support for _, s in support)
            obs.update(
                output=[{"sentence": sentence, "support": round(s, 3)} for sentence, s in support],
                **({"level": "WARNING"} if low else {}),
            )
        # Порядок ключей тот же, что у verify_answer
        checks.update({"unsupported_numbers": numbers, "invalid_citations": invalid, **support_summary(support)})
        if relevance is None and self.relevance_scorer is not None:
            with span("relevance", as_type="evaluator", input={"question": question, "answer": text}) as obs:
                relevance = self.relevance_scorer(question, text)
                obs.update(output={"score": round(float(relevance), 4), "threshold": self.min_answer_relevance})
        checks["answer_relevance"] = None if relevance is None else round(float(relevance), 4)
        cited = [n for n in extract_citations(text) if 1 <= n <= len(passages)]
        problems = []
        # Модель иногда отвечает одной ссылкой «[1]» без текста: проверять в ней нечего, но и ответа нет
        if not re.search(r"\w", strip_citations(text)):
            problems.append("ответ без текста — только ссылка на фрагмент")
        if checks["unsupported_numbers"]:
            problems.append("числа, которых нет в тексте закона: " + ", ".join(checks["unsupported_numbers"]))
        if checks["min_sentence_support"] < self.min_sentence_support:
            problems.append("утверждения, не подтверждённые текстом закона")
        if self.min_answer_relevance is not None and relevance is not None and relevance < self.min_answer_relevance:
            problems.append("ответ не относится к заданному вопросу")
        # NLI медленнее остальных проверок: не считается, если ответ уже отклонён
        if entailment is None and self.entailment_scorer is not None and self.min_entailment is not None and not problems:
            with span("entailment", as_type="evaluator", input={"answer": text}) as obs:
                entailment = self.entailment_scorer(question, text, cited_passages(text, passages))
                obs.update(output={"probability": round(float(entailment), 4), "threshold": self.min_entailment})
        checks["entailment"] = None if entailment is None else round(float(entailment), 4)
        if self.min_entailment is not None and entailment is not None and entailment < self.min_entailment:
            problems.append("ответ не следует из цитируемого фрагмента")
        checks["problems"] = problems

        if self.verify and problems:
            # Сам ответ (и выдуманные в нём числа) не показывается; причины — в checks["problems"]
            return Answer(STATUS_UNVERIFIED, UNVERIFIED[self.lang], passages, raw=raw, cited=[1], checks=checks, usage=usage)
        shown = tidy_answer(text, passages)
        return Answer(STATUS_ANSWERED, shown, passages, raw=raw, cited=cited or [1], checks=checks, usage=usage)
