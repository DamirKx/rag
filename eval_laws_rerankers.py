"""Готовые реранкеры и их ансамбли на разговорных вопросах (корпус законов, кандидаты — как в веб-демо).

Откуда вопрос. Разбор трасс Langfuse (25.11.2026, eval_laws_colloquial.py --langfuse) показал: у 32 вопросов из 80
набора 100 правильная статья среди трёх лучших, но оценка реранкера bge-reranker-v2-m3 ниже порога уверенности 0,6 —
ответа нет; больший пул кандидатов и другие модели эмбеддингов не помогли (eval_laws_pool.py, eval_laws_embedders.py).
Проверяется, ранжирует ли другой готовый реранкер увереннее, не завышая оценки вопросам вне корпуса:
    BAAI/bge-reranker-v2-m3 (сейчас) · Qwen/Qwen3-Reranker-0.6B · mixedbread-ai/mxbai-rerank-base-v2 ·
    jinaai/jina-reranker-v3 (оценивает список целиком, собственный код модели; лицензия CC BY-NC — только для
    исследования) · среднее bge + Qwen3 · среднее bge + mxbai (у этих трёх оценки 0–1).
Alibaba-NLP/gte-multilingual-reranker-base не загружается с transformers 5.17 (тип модели «gte» неизвестен, а прежняя
ревизия с собственным кодом падает на видеокарте) — не проверялся.

Одинаково для всех: словарь, гибрид по тексту с заголовком статьи, 20 кандидатов (как в веб-демо); реранкер видит
текст чанка. Оценка пары «вопрос — чанк» от других кандидатов не зависит (кроме jina, которая сравнивает весь список),
поэтому каждый реранкер оценивает кандидатов каждого вопроса один раз.

Честная проверка — правило выбора задано до прогона (как 24.11, eval_laws_search.py):
- порог уверенности каждого варианта — чуть выше наибольшей оценки вопроса ВНЕ корпуса на отладочных вопросах
  (colloquial_questions_independent.json — 50, colloquial_questions.json — 59); для bge он же — текущий 0,6 по смыслу
  (lq57 = 0,557), в таблице bge показан и с порогом веб-демо 0,6;
- выбор — на отладочных вопросах: больше вопросов «правильная статья среди 3 лучших чанков и оценка не ниже порога»;
  при равенстве — больше «среди 3 лучших»; затем текущий реранкер;
- проверка — один раз на наборе 100 (colloquial_questions_100.json): тот же показатель и ни одного вопроса вне корпуса
  с оценкой не ниже порога (иначе вариант отклоняется — модель получила бы шанс ответить не по закону).
Только поиск: Ollama и Langfuse не нужны, настройки веб-демо не меняются. Ответы модели для победителя — отдельный прогон.
    python eval_laws_rerankers.py        # → data/laws/rerankers_eval.json
"""

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from ask import default_model
from eval_laws_colloquial import LANG, gold_rank, laws_engine
from eval_laws_pool import SETTINGS
from src.corpus import build_chunk_corpus
from src.laws import load_laws
from src.query_expansion import expand_query
from src.reranker import DEFAULT_RERANKER, CrossEncoderReranker

SETS = {
    "отладочные 50": Path("data/laws/colloquial_questions_independent.json"),
    "отладочные 59": Path("data/laws/colloquial_questions.json"),
    "набор 100": Path("data/laws/colloquial_questions_100.json"),
}
DEV = ("отладочные 50", "отладочные 59")
TEST = "набор 100"
RERANKERS = [DEFAULT_RERANKER, "Qwen/Qwen3-Reranker-0.6B", "mixedbread-ai/mxbai-rerank-base-v2", "jinaai/jina-reranker-v3"]
SHORT = {DEFAULT_RERANKER: "bge", "Qwen/Qwen3-Reranker-0.6B": "Qwen3", "mixedbread-ai/mxbai-rerank-base-v2": "mxbai",
         "jinaai/jina-reranker-v3": "jina-v3"}
ENSEMBLES = {"среднее bge + Qwen3": ("bge", "Qwen3"), "среднее bge + mxbai": ("bge", "mxbai")}
RESULT = Path("data/laws/rerankers_eval.json")
CONTEXT = 3  # сколько лучших чанков получает модель ответа
WEB_GATE = 0.6


class JinaListwise:
    """jina-reranker-v3: модель сравнивает вопрос со всем списком сразу (`model.rerank`), оценка — у каждого документа."""

    def __init__(self, name: str, device: str):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(name, trust_remote_code=True, dtype="auto").to(device).eval()

    def score(self, query: str, documents: List[str]) -> List[float]:
        scores = [float("-inf")] * len(documents)
        for r in self.model.rerank(query, documents):
            scores[int(r["index"])] = float(r["relevance_score"])
        return scores


def load_reranker(name: str, device: str):
    return JinaListwise(name, device) if name.startswith("jinaai/jina-reranker-v3") else CrossEncoderReranker(name, device=device)


def gate_above(scores: List[float]) -> float:
    """Порог чуть выше наибольшей оценки вопроса вне корпуса: ближайшее кратное 0,001 строго выше неё."""
    return round(math.floor(max(scores) * 1000) / 1000 + 0.001, 3) if scores else float("-inf")


def summarize(rows: List[Dict[str, Any]], variant: str, gate: float) -> Dict[str, Any]:
    inside = [r for r in rows if not r["outside"]]
    outside = [r for r in rows if r["outside"]]
    v = lambda r: r["variants"][variant]
    return {
        "questions": len(inside),
        "hit@1": sum(v(r)["rank"] == 1 for r in inside),
        "in_context": sum(v(r)["in_context"] for r in inside),
        "confident_in_context": sum(v(r)["in_context"] and v(r)["top_score"] >= gate for r in inside),
        "outside": len(outside),
        "outside_max_score": round(max((v(r)["top_score"] for r in outside), default=float("nan")), 4),
        "outside_passes_gate": sum(v(r)["top_score"] >= gate for r in outside),
    }


def main() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    params = json.loads(SETTINGS.read_text(encoding="utf-8"))["params"]
    corpus = build_chunk_corpus(load_laws(), {})
    by_id = {c["id"]: c for c in corpus}
    engine = laws_engine(corpus, default_model(LANG))
    pool = engine.rerank_pool
    texts = lambda ids: [engine.rerank_texts.get(d, engine.docs_by_id[d]) for d in ids]

    # Кандидаты — как в веб-демо: словарь, гибрид, пул реранкера
    questions: List[Dict[str, Any]] = []
    for set_name, path in SETS.items():
        for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            query = expand_query(q["question"]) if params["dictionary"] else q["question"]
            ids = [h[0] for h in engine.search(query, mode="hybrid", top_k=pool)]
            questions.append({"set": set_name, "q": q, "query": query, "ids": ids})
    print(f"Вопросов {len(questions)}, кандидатов на вопрос {pool}, устройство {device}", flush=True)

    # Оценки каждого реранкера (модели загружаются по очереди: видеопамяти 4 ГБ)
    scores: Dict[str, List[List[float]]] = {}
    timing: Dict[str, float] = {}
    for name in RERANKERS:
        t0 = time.perf_counter()
        model = load_reranker(name, device)
        t1 = time.perf_counter()
        scores[SHORT[name]] = [model.score(item["query"], texts(item["ids"])) for item in questions]
        timing[SHORT[name]] = round(1000 * (time.perf_counter() - t1) / len(questions), 1)
        print(f"  {name}: загрузка {t1 - t0:.0f} с, {timing[SHORT[name]]} мс на вопрос ({pool} кандидатов)", flush=True)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    for label, (a, b) in ENSEMBLES.items():
        scores[label] = [[(x + y) / 2 for x, y in zip(sa, sb)] for sa, sb in zip(scores[a], scores[b])]

    variants = list(scores)
    rows: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SETS}
    for i, item in enumerate(questions):
        q = item["q"]
        row: Dict[str, Any] = {"id": q["id"], "outside": not q["gold"], "variants": {}}
        for variant in variants:
            ranked = [d for _, d in sorted(zip(scores[variant][i], item["ids"]), key=lambda t: -t[0])]
            top = max(scores[variant][i])
            row["variants"][variant] = {
                "rank": gold_rank(ranked, q["gold"], by_id) if q["gold"] else None,
                "in_context": bool(q["gold"]) and gold_rank(ranked[:CONTEXT], q["gold"], by_id) is not None,
                "top_score": round(top, 4),
            }
        rows[item["set"]].append(row)

    dev_rows = [r for s in DEV for r in rows[s]]
    gates = {v: gate_above([r["variants"][v]["top_score"] for r in dev_rows if r["outside"]]) for v in variants}
    summary = {s: {v: summarize(rows[s], v, gates[v]) for v in variants} for s in SETS}
    summary["отладочные, вместе"] = {v: summarize(dev_rows, v, gates[v]) for v in variants}
    bge_web = {s: summarize(rows[s], "bge", WEB_GATE) for s in SETS}

    dev = summary["отладочные, вместе"]
    chosen = sorted(variants, key=lambda v: (-dev[v]["confident_in_context"], -dev[v]["in_context"], v != "bge"))[0]
    test = summary[TEST]
    accepted = test[chosen]["outside_passes_gate"] == 0

    header = f"{'вариант':24s} {'порог':>6s} {'топ-3':>6s} {'топ-3+порог':>11s} {'Hit@1':>6s}  вне корпуса: макс / ≥ порога"
    for s in ("отладочные, вместе", TEST):
        print(f"\n{s} ({summary[s]['bge']['questions']} с ответом, {summary[s]['bge']['outside']} вне корпуса)\n{header}")
        for v in variants:
            m = summary[s][v]
            mark = " ← выбран на отладочных" if v == chosen else (" ← сейчас" if v == "bge" else "")
            print(f"{v:24s} {gates[v]:6.3f} {m['in_context']:6d} {m['confident_in_context']:11d} {m['hit@1']:6d}  "
                  f"{m['outside_max_score']:.3f} / {m['outside_passes_gate']}{mark}")
        m = bge_web[s] if s in bge_web else summarize(dev_rows, "bge", WEB_GATE)
        print(f"{'bge, порог веб-демо':24s} {WEB_GATE:6.3f} {m['in_context']:6d} {m['confident_in_context']:11d} {m['hit@1']:6d}  "
              f"{m['outside_max_score']:.3f} / {m['outside_passes_gate']}")
    print(f"\nВремя реранкера на вопрос: {timing}")
    print(f"Выбран на отладочных: «{chosen}». Набор 100: топ-3 и порог {test[chosen]['confident_in_context']} против "
          f"{bge_web[TEST]['confident_in_context']} у bge с порогом 0,6; вне корпуса проходят порог: "
          f"{test[chosen]['outside_passes_gate']} — {'принят' if accepted else 'ОТКЛОНЁН (ответ вне корпуса возможен)'}.")

    RESULT.write_text(json.dumps({
        "date": time.strftime("%Y-%m-%d %H:%M"), "pool": pool, "rerankers": RERANKERS, "ensembles": ENSEMBLES,
        "gates_from_dev": gates, "chosen_on_dev": chosen, "accepted_on_test": accepted,
        "rule": "порог — выше макс. оценки вне корпуса на отладочных; выбор — max «топ-3 и порог» на отладочных; "
                "на наборе 100 ни один вопрос вне корпуса не проходит порог",
        "ms_per_question": timing, "summary": summary, "bge_web_gate": bge_web, "per_question": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nРезультат: {RESULT}. Настройки веб-демо не менялись.")


if __name__ == "__main__":
    main()
