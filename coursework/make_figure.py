"""Рисунок 1 курсовой — архитектура подсистемы (coursework/fig1_architecture.png).

    python coursework/make_figure.py

Размер — 16,5 × 7 см (ширина текста страницы и место под рисунок в build_docx.py), 300 dpi, чёрно-белый.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

W, H = 16.5 / 2.54, 7 / 2.54
OUT = Path(__file__).with_name("fig1_architecture.png")
plt.rcParams["font.family"] = "Times New Roman"
FS = 9

fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, text, fill="white", dashed=False, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fill, ec="black", lw=0.8, ls="--" if dashed else "-"))
    ax.text(x, y, text, ha="center", va="center", fontsize=FS, linespacing=1.15,
            fontweight="bold" if bold else "normal")
    return dict(l=x - w / 2, r=x + w / 2, t=y + h / 2, b=y - h / 2, x=x, y=y)


def arrow(p, q, label=None, dx=0.0, dy=0.06, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="black",
                                 ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, label, ha="center", va="bottom", fontsize=FS - 1.5,
                style="italic")


GRAY = "#e6e6e6"
# --- поиск (верхний ряд) ---
y1 = 1.98
ax.text(0.08, H - 0.12, "Поиск", fontsize=FS, style="italic", va="top")
q = box(0.42, y1, 0.66, 0.42, "Вопрос", bold=True)
bm = box(1.58, y1 + 0.37, 1.14, 0.5, "BM25\n(стемминг)", fill=GRAY)
e5 = box(1.58, y1 - 0.37, 1.14, 0.5, "E5 дообученная\n→ FAISS", fill=GRAY)
rrf = box(2.78, y1, 0.72, 0.5, "Слияние\nRRF")
top_n = box(3.72, y1, 0.82, 0.5, "Топ-N\nкандидатов")
rr = box(4.83, y1, 1.22, 0.62, "Реранкер\n(cross-encoder,\nbge-reranker-v2-m3)", fill=GRAY)
top_k = box(5.93, y1, 0.82, 0.62, "Топ-k\nфрагментов\n(акт, статья)")

arrow((q["r"], q["y"]), (bm["l"], bm["y"]))
arrow((q["r"], q["y"]), (e5["l"], e5["y"]))
arrow((bm["r"], bm["y"]), (rrf["l"], rrf["y"]))
arrow((e5["r"], e5["y"]), (rrf["l"], rrf["y"]))
arrow((rrf["r"], y1), (top_n["l"], y1))
arrow((top_n["r"], y1), (rr["l"], y1))
arrow((rr["r"], y1), (top_k["l"], y1))

# --- ответ (нижний ряд, справа налево) ---
y2 = 0.66
ax.plot([0.08, W - 0.08], [1.29, 1.29], color="black", lw=0.5, ls=":")
ax.text(W - 0.08, 1.22, "Ответ", fontsize=FS, style="italic", va="top", ha="right")
gate = box(5.93, y2, 0.82, 0.5, "Порог\nуверенности")
llm = box(4.62, y2, 1.12, 0.5, "Qwen2.5-3B\n(локально)", fill=GRAY)
chk = box(3.2, y2, 1.24, 0.5, "Проверка ответа\nпо тексту закона")
ans = box(1.2, y2 + 0.27, 1.5, 0.4, "Ответ со ссылками\nна статьи", bold=True)
quote = box(1.2, y2 - 0.27, 1.5, 0.4, "Цитата закона\n(пункты статьи)", bold=True)

arrow((top_k["x"], top_k["b"]), (gate["x"], gate["t"]))
arrow((gate["l"], y2), (llm["r"], y2), "выше")
arrow((llm["l"], y2), (chk["r"], y2))
arrow((chk["l"], y2 + 0.1), (ans["r"], ans["y"]), "прошёл", dy=0.08)
arrow((chk["l"], y2 - 0.1), (quote["r"], quote["y"]), "отказ / отклонён", dx=0.12, dy=-0.3)
ax.text(gate["x"], gate["b"] - 0.08, "ниже — только\nнайденные статьи", ha="center", va="top", fontsize=FS - 1.5,
        style="italic")

fig.savefig(OUT, dpi=300)
print(OUT)
