"""Соседние статьи в кандидатах реранкера: связанные нормы в законе обычно стоят рядом.

Откуда вопрос. Разбор 23 вопросов набора 100, где правильная статья потерялась до модели (25.11.2026): в четырёх поиск
нашёл соседнюю статью той же главы — «выговор» → ТК ст. 64 (взыскания) вместо ст. 66 (сроки взыскания), «развод без
согласия» → Кодекс о браке ст. 19 вместо ст. 20, «брошенный дом» → ГК ст. 242 вместо ст. 240, «потеря кормильца» →
Социальный кодекс ст. 237 вместо ст. 234. Вопрос о сроке или праве, а поиск цепляется за главное существительное.

Варианты (реранкер bge по вопросу со словарём, как в веб-демо):
- «сейчас» — 20 кандидатов гибрида;
- «Б1»     — к ним добавляются все чанки статей с номером ±1 от статей трёх лучших чанков после реранкера
             (в том же законе; «74-1» считается статьёй 74), затем реранкер оценивает всех заново;
- «Б2»     — то же для ±2.

Сокращения из самих законов (идея «В») не проверялись: в корпусе нет ни одного определения вида «(далее – АСП)»,
а «АСП» не встречается вовсе — извлекать нечего.

Честная проверка — правило задано до прогона (как в eval_laws_rerankers.py): порог уверенности каждого варианта — чуть
выше наибольшей оценки вопроса вне корпуса на отладочных вопросах (50 + 59); выбор — на отладочных по числу вопросов
«правильная статья среди 3 лучших и оценка не ниже порога», затем «среди 3 лучших», затем текущий вариант; на наборе
100 ни один вопрос вне корпуса не должен проходить порог. Идея взята из ошибок набора 100 — его цифры для неё
не независимы. Только поиск: Ollama и Langfuse не нужны, настройки веб-демо не меняются.
    python eval_laws_neighbors.py        # → data/laws/neighbors_eval.json
"""

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from ask import default_model
from eval_laws_colloquial import LANG, gold_rank, laws_engine
from eval_laws_rerankers import CONTEXT, DEV, SETS, TEST, WEB_GATE, gate_above, summarize
from src.corpus import build_chunk_corpus
from src.laws import load_laws
from src.query_expansion import expand_query
from src.reranker import DEFAULT_RERANKER, CrossEncoderReranker

RESULT = Path("data/laws/neighbors_eval.json")
VARIANTS = {"сейчас": 0, "Б1": 1, "Б2": 2}


def article_bases(chunk: Dict[str, Any]) -> Set[Tuple[str, int]]:
    """Статьи чанка как (закон, номер без дефисной части): «ст. 74-1» → 74."""
    return {(chunk["law"], int(n)) for n in re.findall(r"\d+", re.sub(r"-\d+", "", chunk.get("articles", "")))}


def main() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    corpus = build_chunk_corpus(load_laws(), {})
    by_id = {c["id"]: c for c in corpus}
    chunks_of: Dict[Tuple[str, int], List[str]] = defaultdict(list)
    for c in corpus:
        for key in article_bases(c):
            chunks_of[key].append(c["id"])
    engine = laws_engine(corpus, default_model(LANG))
    pool = engine.rerank_pool
    reranker = CrossEncoderReranker(DEFAULT_RERANKER, device=device)
    text = lambda d: engine.rerank_texts.get(d, engine.docs_by_id[d])

    rows: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SETS}
    added: Dict[str, List[int]] = {v: [] for v in VARIANTS}
    t0 = time.perf_counter()
    for set_name, path in SETS.items():
        for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            query = expand_query(q["question"])
            ids = [h[0] for h in engine.search(query, mode="hybrid", top_k=pool)]
            scores = dict(zip(ids, reranker.score(query, [text(d) for d in ids])))
            top3 = sorted(ids, key=lambda d: -scores[d])[:CONTEXT]
            row: Dict[str, Any] = {"id": q["id"], "outside": not q["gold"], "variants": {}}
            for name, width in VARIANTS.items():
                extra: List[str] = []
                if width:
                    near = {(law, n + k) for d in top3 for law, n in article_bases(by_id[d])
                            for k in range(-width, width + 1) if k}
                    extra = sorted({c for key in near for c in chunks_of.get(key, [])} - set(ids))
                    new = [d for d in extra if d not in scores]
                    if new:
                        scores.update(zip(new, reranker.score(query, [text(d) for d in new])))
                cand = ids + extra
                added[name].append(len(extra))
                ranked = sorted(cand, key=lambda d: -scores[d])
                row["variants"][name] = {
                    "rank": gold_rank(ranked, q["gold"], by_id) if q["gold"] else None,
                    "in_context": bool(q["gold"]) and gold_rank(ranked[:CONTEXT], q["gold"], by_id) is not None,
                    "in_candidates": bool(q["gold"]) and gold_rank(cand, q["gold"], by_id) is not None,
                    "top_score": round(scores[ranked[0]], 4),
                }
            rows[set_name].append(row)
    print(f"Вопросов {sum(len(r) for r in rows.values())}; {time.perf_counter() - t0:.0f} с; добавлено соседних чанков "
          f"в среднем: " + ", ".join(f"{v} — {sum(a) / len(a):.1f}" for v, a in added.items()))

    dev_rows = [r for s in DEV for r in rows[s]]
    names = list(VARIANTS)
    gates = {v: gate_above([r["variants"][v]["top_score"] for r in dev_rows if r["outside"]]) for v in names}
    summary = {s: {v: summarize(rows[s], v, gates[v]) for v in names} for s in SETS}
    summary["отладочные, вместе"] = {v: summarize(dev_rows, v, gates[v]) for v in names}
    for s in list(SETS) + ["отладочные, вместе"]:
        rs = dev_rows if s == "отладочные, вместе" else rows[s]
        for v in names:
            summary[s][v]["in_candidates"] = sum(r["variants"][v]["in_candidates"] for r in rs if not r["outside"])
    web = {s: summarize(rows[s], "сейчас", WEB_GATE) for s in SETS}
    dev = summary["отладочные, вместе"]
    chosen = sorted(names, key=lambda v: (-dev[v]["confident_in_context"], -dev[v]["in_context"], v != "сейчас"))[0]
    accepted = summary[TEST][chosen]["outside_passes_gate"] == 0

    header = f"{'вариант':10s} {'порог':>6s} {'кандид.':>7s} {'топ-3':>6s} {'топ-3+порог':>11s} {'Hit@1':>6s}  вне корпуса: макс / ≥ порога"
    for s in ("отладочные, вместе", "отладочные 50", "отладочные 59", TEST):
        m0 = summary[s]["сейчас"]
        print(f"\n{s} ({m0['questions']} с ответом, {m0['outside']} вне корпуса)\n{header}")
        for v in names:
            m = summary[s][v]
            mark = " ← выбран на отладочных" if v == chosen else (" ← сейчас" if v == "сейчас" else "")
            print(f"{v:10s} {gates[v]:6.3f} {m['in_candidates']:7d} {m['in_context']:6d} {m['confident_in_context']:11d} "
                  f"{m['hit@1']:6d}  {m['outside_max_score']:.3f} / {m['outside_passes_gate']}{mark}")
        if s in web:
            m = web[s]
            print(f"{'сейчас 0,6':10s} {WEB_GATE:6.3f} {'':7s} {m['in_context']:6d} {m['confident_in_context']:11d} "
                  f"{m['hit@1']:6d}  {m['outside_max_score']:.3f} / {m['outside_passes_gate']}")
    print(f"\nВыбран на отладочных: «{chosen}»; на наборе 100 вне корпуса проходят порог: "
          f"{summary[TEST][chosen]['outside_passes_gate']} — {'принят' if accepted else 'ОТКЛОНЁН'}.")

    RESULT.write_text(json.dumps({
        "date": time.strftime("%Y-%m-%d %H:%M"), "pool": pool, "reranker": DEFAULT_RERANKER, "widths": VARIANTS,
        "gates_from_dev": gates, "chosen_on_dev": chosen, "accepted_on_test": accepted,
        "summary": summary, "web_gate": web, "per_question": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Результат: {RESULT}. Настройки веб-демо не менялись.")


if __name__ == "__main__":
    main()
