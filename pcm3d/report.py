"""Render descriptive panels exclusively from the supplied aggregate CSVs."""

from ast import literal_eval
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .audit import rows

INK, TEAL, GREY, GRID = "#112E44", "#087971", "#496478", "#D9E3E9"


def style(ax, labels, xlabel, xlim, ticks):
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_yticks(list(range(len(labels))), labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.set_xlabel(xlabel, color=GREY, labelpad=8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)


def interval(ax, y, r, field, color):
    a, b, c = (float(r[x]) for x in ("q1", field, "q3"))
    ax.plot([a, c], [y, y], lw=3, color=color, solid_capstyle="round")
    ax.plot(b, y, "o", color=color, markeredgecolor="white", ms=9, markeredgewidth=1.2)


def render(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    desc = rows("descriptive_summary")
    sym = rows("registration_symmetry_effect")
    pairs = rows("paired_corridor_contrasts")
    dice = {
        (literal_eval(r["group"])[0], r["subset"]): r
        for r in desc
        if r["dataset"] == "anatomical_concordance" and r["metric"] == "dice"
    }
    effect = {r["artery"]: r for r in sym if float(r["threshold"]) == 0.10}
    depth = {
        r["family"]: r
        for r in pairs
        if r["cohort"] == "complete"
        and r["stratum"] == "ALL"
        and r["metric"] == "intracranial_depth_mm"
    }
    fig = plt.figure(figsize=(12, 8.1), facecolor="white")

    def heading(x, y, text, small=False):
        fig.text(
            x,
            y,
            text,
            fontsize=10 if small else 14,
            weight="normal" if small else "bold",
            color=GREY if small else INK,
        )

    heading(0.035, 0.947, "PCM3D   /   Aggregate measurements")
    heading(
        0.035,
        0.913,
        "The first panel uses cases, the second uses atlas channels and the third uses paired lesions.",
        True,
    )
    heading(0.035, 0.836, "A    Atlas and MRI overlap")
    heading(0.035, 0.802, "Median and interquartile range by QC subset", True)
    heading(0.54, 0.836, "B    Mirrored arterial overlap")
    heading(0.54, 0.802, "Zero plane shift at probability threshold 0.10", True)
    a = fig.add_axes([0.22, 0.565, 0.235, 0.195])
    b = fig.add_axes([0.60, 0.565, 0.343, 0.195])
    keys = [(s, q) for s in ("brainstem", "cerebellum") for q in ("strict", "expanded")]
    labels = [f"{s.title()} · {q} ({dice[s, q]['n_cases']})" for s, q in keys]
    style(a, labels, "Dice coefficient", (0.50, 1), [0.5, 0.6, 0.7, 0.8, 0.9, 1])
    for i, k in enumerate(keys):
        interval(a, i, dice[k], "median", INK if k[1] == "strict" else TEAL)
    arteries = ["ICA", "PCA", "PCoA", "VA"]
    style(b, arteries, "Mirrored Dice coefficient", (0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1])
    for i, art in enumerate(arteries):
        x, y = (float(effect[art][c]) for c in ("dice_MNI", "dice_SRI24"))
        b.plot([x, y], [i, i], lw=2, color="#A6B9C4")
        b.plot(x, i, "o", color=INK, ms=8)
        b.plot(y, i, "D", color=TEAL, ms=7)
    b.legend(
        handles=[
            Line2D([], [], ls="", marker=m, color=c, label=s)
            for s, m, c in [("MNI", "o", INK), ("SRI24", "D", TEAL)]
        ],
        loc="lower right",
        bbox_to_anchor=(1.02, -0.02),
        frameon=False,
        fontsize=9,
    )
    heading(0.035, 0.404, "C    Paired depth differences")
    heading(
        0.035,
        0.37,
        "Ipsilateral minus contralateral depth across 152 lesions with complete canonical rays. Bars show the interquartile range.",
        True,
    )
    c = fig.add_axes([0.22, 0.156, 0.57, 0.178])
    names = {
        "ANTERIOR_PETROSAL_KAWASE": "Anterior petrosal",
        "POSTERIOR_PETROSAL_RETROLABYRINTHINE": "Posterior petrosal",
        "RETROSIGMOID": "Retrosigmoid",
    }
    style(
        c,
        list(names.values()),
        "Within-lesion difference (mm)",
        (-60, 1),
        range(-60, 1, 10),
    )
    c.axvline(0, color=INK, lw=1)
    for i, f in enumerate(names):
        r = depth[f]
        interval(c, i, r, "effect", TEAL)
        c.text(
            1.015,
            i,
            "{:.1f}  [{:.1f}, {:.1f}]".format(
                *(float(r[v]) for v in ("effect", "q1", "q3"))
            ),
            transform=c.get_yaxis_transform(),
            va="center",
            color=INK,
            fontsize=10,
        )
    heading(
        0.035,
        0.028,
        "These measurements describe model geometry. Negative differences indicate shorter ipsilateral distances in the model.",
        True,
    )
    names = []
    for ext in ("png", "pdf"):
        p = out / f"measurements.{ext}"
        fig.savefig(p, dpi=180, metadata={"CreationDate": None} if ext == "pdf" else {})
        names.append(str(p))
    plt.close(fig)
    return names
