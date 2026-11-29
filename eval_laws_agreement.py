"""Уверенность поиска по согласию двух формулировок вопроса: исходной и со словарём.

Откуда вопрос (eval_laws_query.py, 25.11.2026): оценка реранкера bge на разговорных вопросах отражает скорее
совпадение терминов закона, чем правильность найденного. Без словаря реранкер чаще ставит правильную статью выше,
но почти не уверен (0,00–0,26); со словарём уверен — иногда в чужой статье (nq062: 0,92 на статье об услугах вместо
статьи о товарах, nq074: 0,90 на Трудовом кодексе вместо Социального). Порог уверенности 0,6 держится из-за вопроса
вне корпуса lq57 (0,557). Если высокие оценки вопросов вне корпуса и «уверенные промахи» вызваны словарём, их можно
погасить согласием двух формулировок — и порог опустится сам.

Ранжирование как в веб-демо: кандидаты (гибрид, пул 20) и реранкер по вопросу со словарём; тройку лучших получает модель.
Меняется только уверенность — число, по которому система решает, отвечать ли:
- «сейчас»               — оценка лучшей статьи по вопросу со словарём;
- «согласие, тройка»     — она же, если эта статья входит в тройку лучших по исходному вопросу (те же кандидаты,
                           реранкер по исходному вопросу), иначе 0;
- «согласие, 1-е место»  — она же, если эта статья и по исходному вопросу на первом месте, иначе 0;
- «среднее двух оценок»  — среднее оценок этой статьи по вопросу со словарём и по исходному.

Честная проверка — правило задано до прогона (как в eval_laws_rerankers.py): порог каждого варианта — чуть выше
наибольшей уверенности вопроса вне корпуса на отладочных вопросах (50 + 59); выбор — на отладочных по числу вопросов
«правильная статья среди 3 лучших и уверенность не ниже порога», затем текущий вариант; на наборе 100 ни один вопрос
вне корпуса не должен проходить порог. Идея взята из разбора ошибок набора 100 — его цифры для неё не независимы.
Только поиск: Ollama и Langfuse не нужны, настройки веб-демо не меняются.
    python eval_laws_agreement.py        # → data/laws/agreement_eval.json
"""

import json
import re
import sys
import time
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

RESULT = Path("data/laws/agreement_eval.json")
VARIANTS = ["сейчас", "согласие, тройка", "согласие, 1-е место", "среднее двух оценок"]


def article_keys(chunk: Dict[str, Any]) -> Set[Tuple[str, str]]:
    """Статьи чанка: (закон, номер статьи); чанк без номера — (закон, «»)."""
    numbers = re.findall(r"\d+(?:-\d+)?", chunk.get("articles", ""))
    return {(chunk["law"], n) for n in numbers} or {(chunk["law"], "")}


def main() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    corpus = build_chunk_corpus(load_laws(), {})
    by_id = {c["id"]: c for c in corpus}
    engine = laws_engine(corpus, default_model(LANG))
    pool = engine.rerank_pool
    reranker = CrossEncoderReranker(DEFAULT_RERANKER, device=device)
    text = lambda d: engine.rerank_texts.get(d, engine.docs_by_id[d])

    rows: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SETS}
    t0 = time.perf_counter()
    for set_name, path in SETS.items():
        for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            original = q["question"]
            expanded = expand_query(original)
            ids = [h[0] for h in engine.search(expanded, mode="hybrid", top_k=pool)]
            docs = [text(d) for d in ids]
            s_exp = dict(zip(ids, reranker.score(expanded, docs)))
            s_orig = dict(zip(ids, reranker.score(original, docs))) if expanded != original else s_exp
            ranked = sorted(ids, key=lambda d: -s_exp[d])
            ranked_orig = sorted(ids, key=lambda d: -s_orig[d])
            top = ranked[0]
            top_keys = article_keys(by_id[top])
            in_orig_top3 = bool(top_keys & set().union(*(article_keys(by_id[d]) for d in ranked_orig[:CONTEXT])))
            orig_first = bool(top_keys & article_keys(by_id[ranked_orig[0]]))
            confidence = {
                "сейчас": s_exp[top],
                "согласие, тройка": s_exp[top] if in_orig_top3 else 0.0,
                "согласие, 1-е место": s_exp[top] if orig_first else 0.0,
                "среднее двух оценок": (s_exp[top] + s_orig[top]) / 2,
            }
            base = {
                "rank": gold_rank(ranked, q["gold"], by_id) if q["gold"] else None,
                "in_context": bool(q["gold"]) and gold_rank(ranked[:CONTEXT], q["gold"], by_id) is not None,
            }
            rows[set_name].append({
                "id": q["id"], "outside": not q["gold"], "dictionary": expanded != original,
                "top_original_score": round(s_orig[top], 4),
                "variants": {v: {**base, "top_score": round(c, 4)} for v, c in confidence.items()},
            })
    print(f"Вопросов {sum(len(r) for r in rows.values())}; {time.perf_counter() - t0:.0f} с")

    dev_rows = [r for s in DEV for r in rows[s]]
    gates = {v: gate_above([r["variants"][v]["top_score"] for r in dev_rows if r["outside"]]) for v in VARIANTS}
    summary = {s: {v: summarize(rows[s], v, gates[v]) for v in VARIANTS} for s in SETS}
    summary["отладочные, вместе"] = {v: summarize(dev_rows, v, gates[v]) for v in VARIANTS}
    web = {s: summarize(rows[s], "сейчас", WEB_GATE) for s in SETS}
    dev = summary["отладочные, вместе"]
    chosen = sorted(VARIANTS, key=lambda v: (-dev[v]["confident_in_context"], v != "сейчас"))[0]
    accepted = summary[TEST][chosen]["outside_passes_gate"] == 0

    # Какой вопрос вне корпуса задаёт порог на отладочных
    for v in VARIANTS:
        worst = max((r for r in dev_rows if r["outside"]), key=lambda r: r["variants"][v]["top_score"])
        print(f"  порог «{v}» = {gates[v]:.3f} — задаёт {worst['id']} ({worst['variants'][v]['top_score']:.3f})")

    header = f"{'вариант':22s} {'порог':>6s} {'топ-3':>6s} {'топ-3+порог':>11s}  вне корпуса: макс / ≥ порога"
    for s in ("отладочные, вместе", "отладочные 50", "отладочные 59", TEST):
        m0 = summary[s]["сейчас"]
        print(f"\n{s} ({m0['questions']} с ответом, {m0['outside']} вне корпуса)\n{header}")
        for v in VARIANTS:
            m = summary[s][v]
            mark = " ← выбран на отладочных" if v == chosen else (" ← сейчас" if v == "сейчас" else "")
            print(f"{v:22s} {gates[v]:6.3f} {m['in_context']:6d} {m['confident_in_context']:11d}  "
                  f"{m['outside_max_score']:.3f} / {m['outside_passes_gate']}{mark}")
        if s in web:
            m = web[s]
            print(f"{'сейчас, порог 0,6':22s} {WEB_GATE:6.3f} {m['in_context']:6d} {m['confident_in_context']:11d}  "
                  f"{m['outside_max_score']:.3f} / {m['outside_passes_gate']}")
    print(f"\nВыбран на отладочных: «{chosen}»; на наборе 100 вне корпуса проходят порог: "
          f"{summary[TEST][chosen]['outside_passes_gate']} — {'принят' if accepted else 'ОТКЛОНЁН'}.")

    RESULT.write_text(json.dumps({
        "date": time.strftime("%Y-%m-%d %H:%M"), "pool": pool, "reranker": DEFAULT_RERANKER,
        "gates_from_dev": gates, "chosen_on_dev": chosen, "accepted_on_test": accepted,
        "summary": summary, "web_gate": web, "per_question": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Результат: {RESULT}. Настройки веб-демо не менялись.")


if __name__ == "__main__":
    main()
