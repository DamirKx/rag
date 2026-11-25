"""Словарь «разговорное → юридическое» как отдельный запрос: не даёт ли он увести поиск в чужой закон.

Откуда вопрос. Разбор 23 вопросов набора 100, где правильная статья потерялась до модели (25.11.2026): примерно в 9
словарь дописал к вопросу термины по одному слову невпопад, и поиск ушёл в чужой закон («прорвало трубу в съёмной
квартире» → «недостатки выполненной работы, права потребителя» → Закон о защите прав потребителей вместо ГК ст. 552;
«меня сократили, сколько заплатит государство» → «по инициативе работодателя» → Трудовой кодекс вместо Социального).
Сейчас (веб-демо) и кандидаты, и оценка реранкера считаются по вопросу со словарём. Варианты (реранкер bge, пул 20):
- «сейчас»       — кандидаты и реранкер по вопросу со словарём;
- «А1»           — кандидаты: гибрид по исходному вопросу и по вопросу со словарём, списки слиты RRF (k = 20, как
                   в гибриде), 20 лучших; реранкер — по исходному вопросу;
- «А2»           — те же кандидаты, реранкер — по вопросу со словарём;
- «А3»           — кандидаты как сейчас, реранкер — по исходному вопросу;
- «без словаря»  — кандидаты и реранкер по исходному вопросу.

Честная проверка — правило задано до прогона (как в eval_laws_rerankers.py): порог уверенности каждого варианта — чуть
выше наибольшей оценки вопроса вне корпуса на отладочных вопросах (50 + 59); выбор — на отладочных по числу вопросов
«правильная статья среди 3 лучших чанков и оценка не ниже порога», затем «среди 3 лучших», затем текущий вариант;
на наборе 100 ни один вопрос вне корпуса не должен проходить порог. Идея взята из ошибок набора 100, поэтому его цифры
для неё — не независимая оценка. Только поиск: Ollama и Langfuse не нужны, настройки веб-демо не меняются.
    python eval_laws_query.py        # → data/laws/query_variants_eval.json
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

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

RESULT = Path("data/laws/query_variants_eval.json")
VARIANTS = ["сейчас", "А1", "А2", "А3", "без словаря"]
RRF_K = 20


def fuse(lists: Sequence[List[str]], n: int, k: int = RRF_K) -> List[str]:
    """Слияние ранжированных списков RRF: n лучших по сумме 1 / (k + место)."""
    score: Dict[str, float] = {}
    for ids in lists:
        for rank, d in enumerate(ids, 1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))[:n]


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
    changed = 0
    t0 = time.perf_counter()
    for set_name, path in SETS.items():
        for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            original = q["question"]
            expanded = expand_query(original)
            changed += expanded != original
            cand_orig = [h[0] for h in engine.search(original, mode="hybrid", top_k=pool)]
            cand_exp = [h[0] for h in engine.search(expanded, mode="hybrid", top_k=pool)]
            cand_fused = fuse([cand_orig, cand_exp], pool)
            union = sorted(set(cand_orig) | set(cand_exp) | set(cand_fused))
            s_orig = dict(zip(union, reranker.score(original, [text(d) for d in union])))
            s_exp = dict(zip(union, reranker.score(expanded, [text(d) for d in union]))) if expanded != original else s_orig
            setups = {"сейчас": (cand_exp, s_exp), "А1": (cand_fused, s_orig), "А2": (cand_fused, s_exp),
                      "А3": (cand_exp, s_orig), "без словаря": (cand_orig, s_orig)}
            row: Dict[str, Any] = {"id": q["id"], "outside": not q["gold"], "variants": {}}
            for name, (ids, sc) in setups.items():
                ranked = sorted(ids, key=lambda d: -sc[d])
                row["variants"][name] = {
                    "rank": gold_rank(ranked, q["gold"], by_id) if q["gold"] else None,
                    "in_context": bool(q["gold"]) and gold_rank(ranked[:CONTEXT], q["gold"], by_id) is not None,
                    "in_candidates": bool(q["gold"]) and gold_rank(ids, q["gold"], by_id) is not None,
                    "top_score": round(sc[ranked[0]], 4),
                }
            rows[set_name].append(row)
    print(f"Вопросов {sum(len(r) for r in rows.values())}, словарь изменил {changed}; {time.perf_counter() - t0:.0f} с")

    dev_rows = [r for s in DEV for r in rows[s]]
    gates = {v: gate_above([r["variants"][v]["top_score"] for r in dev_rows if r["outside"]]) for v in VARIANTS}
    summary = {s: {v: summarize(rows[s], v, gates[v]) for v in VARIANTS} for s in SETS}
    summary["отладочные, вместе"] = {v: summarize(dev_rows, v, gates[v]) for v in VARIANTS}
    for s in list(SETS) + ["отладочные, вместе"]:
        rs = dev_rows if s == "отладочные, вместе" else rows[s]
        for v in VARIANTS:
            summary[s][v]["in_candidates"] = sum(r["variants"][v]["in_candidates"] for r in rs if not r["outside"])
    web = {s: summarize(rows[s], "сейчас", WEB_GATE) for s in SETS}

    dev = summary["отладочные, вместе"]
    chosen = sorted(VARIANTS, key=lambda v: (-dev[v]["confident_in_context"], -dev[v]["in_context"], v != "сейчас"))[0]
    accepted = summary[TEST][chosen]["outside_passes_gate"] == 0

    header = f"{'вариант':14s} {'порог':>6s} {'кандид.':>7s} {'топ-3':>6s} {'топ-3+порог':>11s} {'Hit@1':>6s}  вне корпуса: макс / ≥ порога"
    for s in ("отладочные, вместе", "отладочные 50", "отладочные 59", TEST):
        m0 = summary[s]["сейчас"]
        print(f"\n{s} ({m0['questions']} с ответом, {m0['outside']} вне корпуса)\n{header}")
        for v in VARIANTS:
            m = summary[s][v]
            mark = " ← выбран на отладочных" if v == chosen else (" ← сейчас" if v == "сейчас" else "")
            print(f"{v:14s} {gates[v]:6.3f} {m['in_candidates']:7d} {m['in_context']:6d} {m['confident_in_context']:11d} "
                  f"{m['hit@1']:6d}  {m['outside_max_score']:.3f} / {m['outside_passes_gate']}{mark}")
        if s in web:
            m = web[s]
            print(f"{'сейчас, 0,6':14s} {WEB_GATE:6.3f} {'':7s} {m['in_context']:6d} {m['confident_in_context']:11d} "
                  f"{m['hit@1']:6d}  {m['outside_max_score']:.3f} / {m['outside_passes_gate']}")
    print(f"\nВыбран на отладочных: «{chosen}»; на наборе 100 вне корпуса проходят порог: "
          f"{summary[TEST][chosen]['outside_passes_gate']} — {'принят' if accepted else 'ОТКЛОНЁН'}.")

    RESULT.write_text(json.dumps({
        "date": time.strftime("%Y-%m-%d %H:%M"), "pool": pool, "reranker": DEFAULT_RERANKER, "rrf_k": RRF_K,
        "gates_from_dev": gates, "chosen_on_dev": chosen, "accepted_on_test": accepted,
        "summary": summary, "web_gate": web, "per_question": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Результат: {RESULT}. Настройки веб-демо не менялись.")


if __name__ == "__main__":
    main()
