"""Génère les graphiques du rapport à partir de results/metrics.json.

    python -m detection.make_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .keypoints import KEYPOINT_NAMES, KEYPOINT_NAMES_FR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _hbar(ax, labels, values, color=BLUE, fmt="{:.2f}", xlim=None):
    y = np.arange(len(labels))
    ax.barh(y, values, color=color, height=0.62, edgecolor="white", linewidth=1.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values):
        ax.text(v + (xlim[1] if xlim else max(values)) * 0.01, yi, fmt.format(v),
                va="center", fontsize=9, color=INK)
    if xlim:
        ax.set_xlim(*xlim)


def main(metrics_path=ROOT / "results" / "metrics.json", out=ROOT / "docs" / "figures"):
    m = json.loads(Path(metrics_path).read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    V = m["variants"]

    # 1. Précision n vs s (split val)
    keys = [("AP", "AP OKS\n[.50:.95]"), ("AP50", "AP50"), ("mean_oks_matched", "OKS moyen\n(personnes appariées)"),
            ("PCK@0.2", "PCK@0.2")]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(keys))
    w = 0.36
    for k, (v, c) in enumerate([("n", BLUE), ("s", ORANGE)]):
        if v not in V:
            continue
        vals = [V[v]["evaluation"]["val"][key] for key, _ in keys]
        bars = ax.bar(x + (k - 0.5) * w, vals, w - 0.03, color=c, label=f"YOLOv8{v}-pose")
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [lab for _, lab in keys])
    ax.set_ylim(0, 1.1)
    ax.grid(axis="x", visible=False)
    ax.set_title("Précision sur coco8-pose (val, 14 personnes annotées)", loc="left")
    ax.legend(frameon=False, loc="upper left", ncols=2)
    fig.savefig(out / "precision_n_vs_s.png")
    plt.close(fig)

    # 2. Temps d'inférence n vs s
    fig, ax = plt.subplots(figsize=(6, 1.9))
    labs = [f"YOLOv8{v}-pose" for v in V]
    vals = [V[v]["speed"]["inference_ms_mean"] for v in V]
    _hbar(ax, labs, vals, color=BLUE, fmt="{:.0f} ms", xlim=(0, max(vals) * 1.2))
    ax.set_xlabel("Temps d'inférence moyen par image (CPU, 640 px)")
    ax.set_title("Vitesse : modèle nano vs small", loc="left")
    fig.savefig(out / "vitesse_n_vs_s.png")
    plt.close(fig)

    # 3. OKS par articulation (n, val + train)
    ev = [V["n"]["evaluation"][s]["oks_per_keypoint"] for s in V["n"]["evaluation"]]
    vals = [np.nanmean([e[n] for e in ev if e[n] is not None] or [np.nan]) for n in KEYPOINT_NAMES]
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    _hbar(ax, [KEYPOINT_NAMES_FR[n] for n in KEYPOINT_NAMES], vals, xlim=(0, 1.08))
    ax.set_xlabel("OKS moyen de l'articulation (1 = position parfaite)")
    ax.set_title("Précision par articulation — YOLOv8n-pose", loc="left")
    fig.savefig(out / "oks_par_articulation.png")
    plt.close(fig)

    # 4. Vitesse vs taille d'entrée
    sp = m["speed_vs_imgsz"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    xs = [f"{s['imgsz']} px" for s in sp]
    vals = [s["inference_ms_mean"] for s in sp]
    bars = ax.bar(xs, vals, color=BLUE, width=0.55)
    for b, s in zip(bars, sp):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3,
                f"{s['inference_ms_mean']:.0f} ms\n{s['fps']:.0f} img/s", ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_ylabel("ms par image (CPU)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Temps d'inférence selon la taille d'entrée (YOLOv8n)", loc="left")
    fig.savefig(out / "vitesse_vs_taille.png")
    plt.close(fig)

    # 5. Robustesse
    rows = [r for r in m["robustness"]["rows"] if r["condition"] != "originale"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    _hbar(ax, [r["condition"] for r in rows], [r["oks_vs_ref"] for r in rows], xlim=(0, 1.08))
    ax.set_xlabel("OKS par rapport à la prédiction sur l'image d'origine")
    ax.set_title(f"Robustesse aux dégradations — {m['robustness']['image']}", loc="left")
    fig.savefig(out / "robustesse.png")
    plt.close(fig)

    print(f"Figures enregistrées dans {out}")


if __name__ == "__main__":
    main()
