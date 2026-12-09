"""Переписывание разговорного вопроса языком закона локальной LLM перед поиском.

Откуда вопрос (25.11.2026). Разбор трасс и восемь проверок поиска (пул, эмбеддеры, реранкеры, словарь отдельным
запросом, согласие формулировок, соседние статьи) показали: уверенность реранкера на разговорных вопросах отражает
совпадение слов с законом, а не правильность найденного; перестановками моделей и кандидатов это не исправить.
Здесь проверяется прямой способ закрыть разрыв: локальная Qwen2.5-3B (та же, что отвечает в веб-демо, через Ollama)
переписывает вопрос языком законодательства, поиск идёт и по нему.

ВНИМАНИЕ: правила курсовой разрешают LLM только для ответа; LLM в поиске — исследовательская проверка, в веб-демо
не включается без разрешения преподавательницы.

Два этапа — чтобы Ollama и реранкер не делили видеопамять 4 ГБ:
    python eval_laws_rewrite.py --rewrite   # нужна Ollama: переписать 209 вопросов → data/laws/rewrites.json
    python eval_laws_rewrite.py             # только поиск (Ollama не нужна) → data/laws/rewrite_eval.json
Ответы LLM кэшируются (data/laws/rewrite_cache.jsonl): повторный --rewrite модель не вызывает.

Облачная модель (диплом, этап 2; ключ в .env, см. src/cloud_llm.py) — те же подсказка и правило выбора, свои файлы
rewrites_<модель>.json, rewrite_cache_<модель>.jsonl, rewrite_eval_<модель>.json:
    python eval_laws_rewrite.py --rewrite --llm gemini-3.5-flash-lite   # 209 запросов, видеокарта не нужна
    python eval_laws_rewrite.py --llm gemini-3.5-flash-lite             # поиск по переписанным

Варианты (реранкер bge, пул 20; «вопрос» — исходный вопрос со словарём, как в веб-демо; «переписанный» — без словаря):
- «сейчас» — кандидаты и реранкер по вопросу;
- «П1»     — кандидаты и реранкер по переписанному;
- «П2»     — кандидаты: гибрид по вопросу и по переписанному, слиты RRF (k = 20), 20 лучших; реранкер по вопросу;
- «П3»     — те же кандидаты, реранкер по переписанному;
- «П4»     — те же кандидаты, реранкер по «вопрос + переписанный».

Примеры в подсказке LLM — на темы вне корпуса и вне проверочных вопросов (дроны, фейерверки), чтобы не подсказать
ответ. Честная проверка — правило задано до прогона (как в eval_laws_rerankers.py): порог каждого варианта — чуть
выше наибольшей оценки вопроса вне корпуса на отладочных (50 + 59); выбор — на отладочных по числу «правильная статья
среди 3 лучших и оценка не ниже порога», затем «среди 3 лучших», затем текущий вариант; на наборе 100 ни один вопрос
вне корпуса не должен проходить порог. Настройки веб-демо не меняются.
"""

import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from eval_laws_rerankers import CONTEXT, DEV, SETS, TEST, WEB_GATE, gate_above, summarize

REWRITES = Path("data/laws/rewrites.json")
CACHE = Path("data/laws/rewrite_cache.jsonl")
RESULT = Path("data/laws/rewrite_eval.json")
# --llm gemini-…: переписывает облачная модель (src/cloud_llm.py, ключ в .env; диплом, этап 2) — свои файлы
# переписанных вопросов, кэша и результата, прежние (Qwen2.5-3B) не меняются
LLM = sys.argv[sys.argv.index("--llm") + 1] if "--llm" in sys.argv else None
if LLM:
    _slug = re.sub(r"[^\w.-]", "_", LLM)
    REWRITES = Path(f"data/laws/rewrites_{_slug}.json")
    CACHE = Path(f"data/laws/rewrite_cache_{_slug}.jsonl")
    RESULT = Path(f"data/laws/rewrite_eval_{_slug}.json")
VARIANTS = ["сейчас", "П1", "П2", "П3", "П4"]
MAX_LEN = 400  # длиннее — значит, модель начала отвечать; берём исходный вопрос
CJK = re.compile(r"[　-〿㐀-䶿一-鿿＀-￯]")

SYSTEM = (
    "Ты помощник юриста Республики Казахстан. Тебе дают вопрос гражданина, написанный разговорным языком. "
    "Перепиши его одним предложением так, как он звучал бы в тексте законодательства РК: замени бытовые слова "
    "юридическими терминами, которые встречаются в кодексах и законах.\n"
    "Правила:\n"
    "- не отвечай на вопрос;\n"
    "- не называй номера статей и не придумывай факты, которых нет в вопросе;\n"
    "- сохрани все подробности вопроса: возраст, сроки, суммы, кто и что сделал;\n"
    "- пиши по-русски, только переписанный вопрос, без пояснений."
)
EXAMPLES = [
    ("Можно запускать дрон над городом или надо где-то регистрироваться?",
     "Допускается ли использование беспилотного летательного аппарата над населённым пунктом и требуется ли его "
     "государственная регистрация?"),
    ("Сосед каждую ночь пускает фейерверки, это вообще законно?",
     "Допускается ли использование пиротехнических изделий в ночное время в жилой застройке и какая ответственность "
     "установлена за нарушение общественного порядка и тишины?"),
]


def messages(question: str) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for q, a in EXAMPLES:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": question}]


def clean(text: str, question: str) -> str:
    """Первая непустая строка без кавычек и подписей; если пусто или слишком длинно — исходный вопрос.

    Qwen2.5 иногда переходит на китайский посреди фразы: текст обрезается до первого иероглифа."""
    text = CJK.split(text, maxsplit=1)[0]
    line = next((s.strip() for s in text.splitlines() if s.strip()), "")
    for prefix in ("Переписанный вопрос:", "Вопрос:", "Ответ:"):
        if line.startswith(prefix):
            line = line[len(prefix):].strip()
    line = line.strip("«»\"' ")
    return line if line and len(line) <= MAX_LEN else question


def unload(client) -> None:
    """Выгрузить модель из видеопамяти сразу (иначе Ollama держит её ещё 5 минут)."""
    body = json.dumps({"model": client.model, "keep_alive": 0}).encode("utf-8")
    try:
        urllib.request.urlopen(urllib.request.Request(f"{client.url}/api/generate", data=body,
                                                      headers={"Content-Type": "application/json"}), timeout=30).read()
    except Exception as e:  # не страшно: выгрузится сама
        print(f"  Не удалось выгрузить модель: {e}")


def rewrite_stage() -> None:
    from src.cloud_llm import CloudLLMError, GeminiClient, is_cloud_model
    from src.generation import DEFAULT_LLM, OllamaClient, OllamaError

    cloud = is_cloud_model(LLM)
    if LLM and not cloud:
        sys.exit(f"--llm {LLM}: поддерживаются облачные модели gemini-…; локальная — без --llm ({DEFAULT_LLM})")
    if cloud:
        client = GeminiClient(LLM, cache_path=str(CACHE))
    else:
        client = OllamaClient(model=DEFAULT_LLM, temperature=0.0, num_ctx=2048, num_predict=120, cache_path=str(CACHE))
    out: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()
    fallback = 0
    for set_name, path in SETS.items():
        for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            try:
                r = client.chat(messages(q["question"]))
            except CloudLLMError as e:
                # Лимит или недоступность облачной модели: не подставлять исходный вопрос молча, а остановиться;
                # полученные ответы уже в кэше — повторный запуск продолжит с этого вопроса
                sys.exit(f"{q['id']}: {e}\nПереписано до остановки: {len(out)}; файл {REWRITES} не записан.")
            except OllamaError as e:  # например, «token repeat limit reached» — модель зациклилась
                r = {"text": f"ОШИБКА: {e}", "latency_s": 0.0, "cached": False}
                r["text_clean"] = q["question"]
            text = r.get("text_clean") or clean(r["text"], q["question"])
            fallback += text == q["question"]
            out[q["id"]] = {"question": q["question"], "rewrite": text, "raw": r["text"], "latency_s": r["latency_s"],
                            "cached": r["cached"]}
            print(f"{q['id']:6s} {q['question']}\n       → {text}", flush=True)
    if not cloud:
        unload(client)
    REWRITES.write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "model": client.model, "system": SYSTEM,
                                    "examples": EXAMPLES, "rewrites": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    lat = [v["latency_s"] for v in out.values() if not v["cached"]]
    print(f"\nПереписано {len(out)} вопросов за {time.perf_counter() - t0:.0f} с"
          + (f" ({sum(lat) / len(lat):.1f} с на вопрос)" if lat else " (всё из кэша)")
          + f"; оставлен исходный (пусто или слишком длинно): {fallback}. → {REWRITES}")


def search_stage() -> None:
    import torch

    from ask import default_model
    from eval_laws_colloquial import LANG, gold_rank, laws_engine
    from eval_laws_query import fuse
    from src.corpus import build_chunk_corpus
    from src.laws import load_laws
    from src.query_expansion import expand_query
    from src.reranker import DEFAULT_RERANKER, CrossEncoderReranker

    if not REWRITES.exists():
        sys.exit(f"Нет {REWRITES}: сначала python eval_laws_rewrite.py --rewrite" + (f" --llm {LLM}" if LLM else " (нужна Ollama)"))
    rewrites = json.loads(REWRITES.read_text(encoding="utf-8"))["rewrites"]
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
            if q["id"] not in rewrites or rewrites[q["id"]]["question"] != q["question"]:
                sys.exit(f"{q['id']}: нет переписанного вопроса или вопрос изменился — повторите --rewrite")
            asked = expand_query(q["question"])
            rewritten = rewrites[q["id"]]["rewrite"]
            both = f"{asked} {rewritten}"
            cand_q = [h[0] for h in engine.search(asked, mode="hybrid", top_k=pool)]
            cand_r = [h[0] for h in engine.search(rewritten, mode="hybrid", top_k=pool)]
            cand_f = fuse([cand_q, cand_r], pool)
            union = sorted(set(cand_q) | set(cand_r) | set(cand_f))
            docs = [text(d) for d in union]
            s_q = dict(zip(union, reranker.score(asked, docs)))
            s_r = dict(zip(union, reranker.score(rewritten, docs)))
            s_b = dict(zip(union, reranker.score(both, docs)))
            setups = {"сейчас": (cand_q, s_q), "П1": (cand_r, s_r), "П2": (cand_f, s_q), "П3": (cand_f, s_r),
                      "П4": (cand_f, s_b)}
            row: Dict[str, Any] = {"id": q["id"], "outside": not q["gold"], "rewrite": rewritten, "variants": {}}
            for name, (ids, sc) in setups.items():
                ranked = sorted(ids, key=lambda d: -sc[d])
                row["variants"][name] = {
                    "rank": gold_rank(ranked, q["gold"], by_id) if q["gold"] else None,
                    "in_context": bool(q["gold"]) and gold_rank(ranked[:CONTEXT], q["gold"], by_id) is not None,
                    "in_candidates": bool(q["gold"]) and gold_rank(ids, q["gold"], by_id) is not None,
                    "top_score": round(sc[ranked[0]], 4),
                    "top": ranked[0],
                }
            rows[set_name].append(row)
    print(f"Вопросов {sum(len(r) for r in rows.values())}; {time.perf_counter() - t0:.0f} с")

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

    for v in VARIANTS:
        worst = max((r for r in dev_rows if r["outside"]), key=lambda r: r["variants"][v]["top_score"])
        print(f"  порог «{v}» = {gates[v]:.3f} — задаёт {worst['id']} ({worst['variants'][v]['top_score']:.3f})")
    header = f"{'вариант':12s} {'порог':>6s} {'кандид.':>7s} {'топ-3':>6s} {'топ-3+порог':>11s} {'Hit@1':>6s}  вне корпуса: макс / ≥ порога"
    for s in ("отладочные, вместе", "отладочные 50", "отладочные 59", TEST):
        m0 = summary[s]["сейчас"]
        print(f"\n{s} ({m0['questions']} с ответом, {m0['outside']} вне корпуса)\n{header}")
        for v in VARIANTS:
            m = summary[s][v]
            mark = " ← выбран на отладочных" if v == chosen else (" ← сейчас" if v == "сейчас" else "")
            print(f"{v:12s} {gates[v]:6.3f} {m['in_candidates']:7d} {m['in_context']:6d} {m['confident_in_context']:11d} "
                  f"{m['hit@1']:6d}  {m['outside_max_score']:.3f} / {m['outside_passes_gate']}{mark}")
        if s in web:
            m = web[s]
            print(f"{'сейчас, 0,6':12s} {WEB_GATE:6.3f} {'':7s} {m['in_context']:6d} {m['confident_in_context']:11d} "
                  f"{m['hit@1']:6d}  {m['outside_max_score']:.3f} / {m['outside_passes_gate']}")
    print(f"\nВыбран на отладочных: «{chosen}»; на наборе 100 вне корпуса проходят порог: "
          f"{summary[TEST][chosen]['outside_passes_gate']} — {'принят' if accepted else 'ОТКЛОНЁН'}.")

    RESULT.write_text(json.dumps({
        "date": time.strftime("%Y-%m-%d %H:%M"), "pool": pool, "reranker": DEFAULT_RERANKER,
        "gates_from_dev": gates, "chosen_on_dev": chosen, "accepted_on_test": accepted,
        "summary": summary, "web_gate": web, "per_question": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Результат: {RESULT}. Настройки веб-демо не менялись.")


if __name__ == "__main__":
    rewrite_stage() if "--rewrite" in sys.argv else search_stage()
