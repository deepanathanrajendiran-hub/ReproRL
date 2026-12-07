"""Render the two README figures (light + dark) from committed results files."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1])
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

THEMES = {
    "light": dict(bg="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", v2="#f47230", v3="#257de0"),
    "dark": dict(bg="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d", v2="#e76624", v3="#338ced"),
}

curves = json.loads((ROOT / "results" / "training_curves.json").read_text())
val = curves["val_checkpoint_progression"]
v2_steps = curves["runs"]["v2_60step_stage1"]["steps"]
v3_steps = curves["runs"]["v3_30step_stage2_from_v2_step40"]["steps"]
prof = json.loads((ROOT / "results" / "systems_profile.json").read_text())
per_turn = prof["prefix_caching_ablation"]["prefill_plus_decode128"]["per_turn"]

# x = cumulative training step; v3 warm-starts from v2 step 40.
V2_CK = [("base_qwen35_9b", 0), ("v2_step30", 30), ("v2_step40", 40), ("v2_step60", 60)]
V3_CK = [("v2_step40", 40), ("v3_step15", 55), ("v3_step30", 70)]


def style_axes(ax, t):
    ax.set_facecolor(t["bg"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=8, length=0, pad=4)
    ax.grid(axis="y", color=t["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def learning_figure(name, t):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.4), sharex=True, gridspec_kw=dict(hspace=0.32))
    fig.patch.set_facecolor(t["bg"])
    panels = [
        ("bug_pass@1", "Val BUG Pass@1 (%)", 100.0),
        ("clean_restraint_acc", "Val CLEAN restraint (%)", 100.0),
    ]
    for ax, (key, title, scale) in zip(axes[:2], panels):
        style_axes(ax, t)
        for ck, color, marker in ((V2_CK, t["v2"], "o"), (V3_CK, t["v3"], "s")):
            xs = [x for _, x in ck]
            ys = [val[k][key] * scale for k, _ in ck]
            ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=6,
                    markeredgecolor=t["bg"], markeredgewidth=1.5, zorder=3)
        ax.set_title(title, loc="left", color=t["text"], fontsize=10, fontweight="bold", pad=6)
        ax.axvline(40, color=t["muted"], linestyle=":", linewidth=1, zorder=1)

    a0, a1, a2 = axes
    a0.set_ylim(0, 40)
    a1.set_ylim(0, 100)
    # Selective direct labels (series identity + the two checkpoints that matter).
    a0.annotate("v2 step 60: BUG collapses (14.1%)", (60, 14.06), xytext=(44, 5), color=t["muted"], fontsize=7.5)
    a0.annotate("Model C\n(v3 step 30): 33.1%", (70, 33.12), xytext=(61, 35.2), color=t["text"], fontsize=7.5)
    a1.annotate("v2 step 60: 91.3%\n(gives up as CLEAN)", (60, 91.25), xytext=(61.2, 79), color=t["muted"], fontsize=7.5)
    a1.annotate("Base 24.4%", (0, 24.37), xytext=(2, 14), color=t["muted"], fontsize=7.5)

    style_axes(a2, t)
    a2.plot([s["step"] for s in v2_steps], [s["kl"] for s in v2_steps], color=t["v2"], linewidth=2, zorder=3)
    a2.plot([40 + s["step"] for s in v3_steps], [s["kl"] for s in v3_steps], color=t["v3"], linewidth=2, zorder=3)
    a2.axvline(40, color=t["muted"], linestyle=":", linewidth=1, zorder=1)
    a2.set_title("KL to base model, per training step", loc="left", color=t["text"], fontsize=10, fontweight="bold", pad=6)
    a2.set_ylim(0, 0.105)
    a2.annotate("KL 0.097", (60, v2_steps[-1]["kl"]), xytext=(50.5, 0.088), color=t["muted"], fontsize=7.5)
    a2.text(39.2, 0.06, "v3 warm-starts\nfrom v2 step 40\n(kl_beta 0.10, cosine LR)", color=t["muted"], fontsize=7.5, va="center", ha="right")
    a2.set_xlabel("Training step (v3 plotted from v2 step 40)", color=t["muted"], fontsize=8.5)
    a2.set_xlim(-2, 74)

    handles = [
        plt.Line2D([], [], color=t["v2"], linewidth=2, marker="o", markersize=6, markeredgecolor=t["bg"], label="v2 (stage 1, lr 2e-5, kl_beta 0.04)"),
        plt.Line2D([], [], color=t["v3"], linewidth=2, marker="s", markersize=6, markeredgecolor=t["bg"], label="v3 (stage 2, Model C)"),
    ]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.085, 0.985), ncol=2, frameon=False, fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(t["text"])
    fig.suptitle("Stage-1 collapse and stage-2 recovery (60-task unseen-repo val split)", x=0.085, y=1.02,
                 ha="left", color=t["text"], fontsize=11.5, fontweight="bold")
    fig.savefig(OUT / f"learning_curves_{name}.png", dpi=200, bbox_inches="tight", facecolor=t["bg"])
    plt.close(fig)


def caching_figure(name, t):
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    fig.patch.set_facecolor(t["bg"])
    style_axes(ax, t)
    turns = [p["turn"] for p in per_turn]
    off = [p["pc_off_wall_s"] for p in per_turn]
    on = [p["pc_on_wall_s"] for p in per_turn]
    ax.plot(turns, off, color=t["v2"], linewidth=2, marker="o", markersize=6, markeredgecolor=t["bg"], markeredgewidth=1.5, zorder=3)
    ax.plot(turns, on, color=t["v3"], linewidth=2, marker="s", markersize=6, markeredgecolor=t["bg"], markeredgewidth=1.5, zorder=3)
    ax.text(9.2, off[-1], "prefix caching off", color=t["text"], fontsize=8.5, va="center")
    ax.text(9.2, on[-1], "prefix caching on", color=t["text"], fontsize=8.5, va="center")
    ax.annotate(f"{off[7]:.1f} s", (8, off[7]), xytext=(7.55, off[7] + 1.3), color=t["muted"], fontsize=7.5)
    ax.annotate(f"{on[7]:.1f} s", (8, on[7]), xytext=(7.6, on[7] - 2.6), color=t["muted"], fontsize=7.5)
    ax.set_xlim(0.6, 10.9)
    ax.set_ylim(0, 21)
    ax.set_xticks(turns)
    ax.set_xlabel("Agent turn (64 trajectories per turn wave; 38 still active at turn 9)", color=t["muted"], fontsize=8.5)
    ax.set_ylabel("Wall-clock per turn wave (s)", color=t["muted"], fontsize=8.5)
    ax.set_title("Prefix caching keeps multi-turn latency flat (2.38x faster prefill + decode)", loc="left",
                 color=t["text"], fontsize=11, fontweight="bold", pad=8)
    fig.savefig(OUT / f"prefix_caching_{name}.png", dpi=200, bbox_inches="tight", facecolor=t["bg"])
    plt.close(fig)


for name, t in THEMES.items():
    learning_figure(name, t)
    caching_figure(name, t)
print(sorted(p.name for p in OUT.iterdir()))
