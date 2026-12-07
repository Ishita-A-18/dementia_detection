"""
Thesis figures from the saved results (no models are re-run).

    python make_figures.py
Output: results/figures/fig<N>_<name>.png (200 dpi) and .pdf

Needs: main / multimodal (audio) / ablation / permutation / ASR /
significance results for both cohorts. The ROC figure needs
results/oof_predictions_significance_<cohort>.csv (from significance.py).
The real-ASR point is added to fig5 once asr_whisper.py has produced
results/asr_whisper_<cohort>_small.en.csv.

Colours: validated categorical palette (slots 1-5, light mode); every
coloured mark is also labelled or in a legend, so identity is never colour alone.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RES = Path("results")
OUT = RES / "figures"

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # validated, fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COHORT = {"dementia": ("All dementia vs control", SLOT[0]), "ad": ("AD only vs control", SLOT[1])}
GROUP_COLOUR = {"lexical": SLOT[0], "pos": SLOT[1], "disfluency": SLOT[2], "semantic": SLOT[3], "annotation": SLOT[4]}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {OUT / name}.png/.pdf")


def pretty(f):
    return f.replace("_", " ")


# ---------------------------------------------------------------------------
def fig_model_comparison():
    models = [
        ("Speech: acoustic (52)", "Acoustic (52)"),
        ("Speech: wav2vec2", "wav2vec2 embeddings"),
        ("Speech: timing (10)", "Speech timing (10)"),
        ("Text: handcrafted w/o annotation (20)", "Handcrafted, no annotation (20)"),
        ("Text: handcrafted (29)", "Handcrafted (29)"),
        ("Text: TF-IDF", "TF-IDF"),
        ("Late (ASR-feasible): handcrafted w/o annot. + TF-IDF + timing", "Fusion, ASR-feasible"),
        ("Late: handcrafted + TF-IDF + timing", "Fusion: handcrafted + TF-IDF + timing"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    y = np.arange(len(models))
    for k, (cohort, (label, colour)) in enumerate(COHORT.items()):
        t = pd.read_csv(RES / f"multimodal_{cohort}_audio.csv").set_index("model")
        m = [t.loc[a, "auc_mean"] for a, _ in models]
        s = [t.loc[a, "auc_std"] for a, _ in models]
        off = (k - 0.5) * 0.28
        ax.errorbar(m, y + off, xerr=s, fmt="o", ms=6, color=colour, ecolor=colour, elinewidth=1.5,
                    capsize=0, mec="white", mew=1, label=label)
        for xi, si, yi in zip(m, s, y + off):
            ax.text(xi + si + 0.008, yi, f"{xi:.2f}", va="center", fontsize=7, color=TEXT2)
    ax.axvline(0.5, color=TEXT2, lw=1, ls=":")
    ax.text(0.505, -0.55, "chance", fontsize=7, color=TEXT2)
    ax.set_yticks(y, [b for _, b in models])
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUC (mean ± SD over 10 × 5-fold speaker-grouped CV)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Text carries most of the signal; fusion with timing is best", loc="left")
    save(fig, "fig1_model_comparison")


# ---------------------------------------------------------------------------
def fig_roc():
    series = [("Late: handcrafted + TF-IDF + timing", "Fusion (full)"), ("Text: TF-IDF", "TF-IDF"),
              ("Text: handcrafted (29)", "Handcrafted (29)"),
              ("Late (ASR-feasible): w/o annot. + TF-IDF + timing", "Fusion, ASR-feasible")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    for ax, (cohort, (title, _)) in zip(axes, COHORT.items()):
        f = RES / f"oof_predictions_significance_{cohort}.csv"
        d = pd.read_csv(f)
        for (col, label), colour in zip(series, SLOT):
            fpr, tpr, _ = roc_curve(d["label"], d[col])
            ax.plot(fpr, tpr, color=colour, label=f"{label} (AUC {roc_auc_score(d['label'], d[col]):.2f})")
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls=":")
        ax.set_title(title, loc="left")
        ax.set_xlabel("False positive rate (1 − specificity)")
        ax.set_aspect("equal")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("True positive rate (sensitivity)")
    fig.suptitle("ROC curves, out-of-fold scores averaged over 10 repeats", x=0.01, ha="left", fontsize=10)
    save(fig, "fig2_roc")


# ---------------------------------------------------------------------------
def fig_permutation_importance(top=12):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9))
    for ax, (cohort, (title, _)) in zip(axes, COHORT.items()):
        d = pd.read_csv(RES / f"permutation_importance_{cohort}.csv").nlargest(top, "auc_drop_mean")[::-1]
        y = np.arange(len(d))
        ax.barh(y, d.auc_drop_mean, height=0.7, color=[GROUP_COLOUR[g] for g in d.group],
                edgecolor="white", linewidth=1)
        ax.errorbar(d.auc_drop_mean, y, xerr=d.auc_drop_std, fmt="none", ecolor=TEXT2, elinewidth=1)
        ax.set_yticks(y, [pretty(f) for f in d.feature])
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left")
        ax.set_xlabel("AUC drop when feature is shuffled")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOUR.values()]
    fig.legend(handles, list(GROUP_COLOUR), ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.12),
               title="Feature group", title_fontsize=8)
    fig.suptitle(f"Top {top} features by permutation importance (handcrafted + logistic regression)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, "fig3_permutation_importance")


# ---------------------------------------------------------------------------
def fig_group_ablation():
    conds = ["without lexical", "without pos", "without disfluency", "without semantic", "without annotation"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    y = np.arange(len(conds))
    for k, (cohort, (label, colour)) in enumerate(COHORT.items()):
        d = pd.read_csv(RES / f"group_ablation_{cohort}.csv").set_index("condition").loc[conds]
        off = (k - 0.5) * 0.38
        ax.barh(y + off, d.delta_auc_vs_full, height=0.36, color=colour, edgecolor="white", lw=1, label=label)
        ax.errorbar(d.delta_auc_vs_full, y + off, xerr=d.delta_auc_std, fmt="none", ecolor=TEXT2, elinewidth=1)
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_yticks(y, [c.replace("without ", "– ").replace("pos", "POS") for c in conds])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in AUC vs all 29 features (paired over 10 repeats)")
    ax.legend(loc="upper left")
    ax.set_title("Removing one feature group at a time", loc="left")
    save(fig, "fig4_group_ablation")


# ---------------------------------------------------------------------------
def fig_asr():
    d = pd.read_csv(RES / "asr_robustness_dementia.csv")
    d = d[d.condition.str.startswith("simulated")]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for (model, short), colour in zip([("Handcrafted (text-only) + LogReg", "Handcrafted (text-only)"),
                                       ("TF-IDF + LogReg", "TF-IDF")], SLOT):
        for setting, ls, mk in [("matched", "-", "o"), ("mismatched", "--", "s")]:
            s = d[(d.model == model) & (d.setting == setting)].sort_values("realised_wer")
            ax.plot(s.realised_wer * 100, s.auc_mean, ls=ls, marker=mk, ms=5, color=colour, mec="white",
                    label=f"{short}, {'train on ASR' if setting == 'matched' else 'train on manual'}")
    whisper = RES / "asr_whisper_dementia_small.en.csv"
    if whisper.exists():
        w = pd.read_csv(whisper)
        for (model, short), colour in zip([("Handcrafted, text-only (20)", "Handcrafted"), ("TF-IDF", "TF-IDF")], SLOT):
            r = w[(w.model == model) & (w.setting == "asr_matched")]
            if len(r):
                ax.plot(r.wer.iloc[0] * 100, r.auc_mean.iloc[0], marker="*", ms=14, color=colour, mec=TEXT,
                        mew=0.8, ls="none", label=f"{short}, real Whisper ASR (train on ASR)")
    ax.set_xlabel("Word error rate (%)")
    ax.set_ylabel("AUC")
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title("Robustness to ASR errors: simulated (lines) vs real Whisper (stars), dementia cohort", loc="left")
    save(fig, "fig5_asr_robustness")


# ---------------------------------------------------------------------------
def fig_significance():
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    base = pd.read_csv(RES / "significance_dementia.csv")
    y = np.arange(len(base))
    for k, (cohort, (label, colour)) in enumerate(COHORT.items()):
        d = pd.read_csv(RES / f"significance_{cohort}.csv")
        off = (k - 0.5) * 0.3
        ax.errorbar(d.boot_delta_auc, y + off,
                    xerr=[d.boot_delta_auc - d.boot_ci_lo, d.boot_ci_hi - d.boot_delta_auc],
                    fmt="o", ms=6, color=colour, ecolor=colour, elinewidth=1.5, mec="white", mew=1, label=label)
        for xi, yi, p in zip(d.boot_ci_hi, y + off, d.p_boot_holm):
            ax.text(xi + 0.004, yi, f"p={p:.2f}" if p >= 0.01 else "p<0.01", va="center", fontsize=6.5, color=TEXT2)
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_xlim(right=ax.get_xlim()[1] + 0.02)
    ax.set_yticks(y, base.comparison)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ΔAUC (A − B), speaker-bootstrap 95% CI;  p Holm-corrected")
    ax.legend(loc="lower right")
    ax.set_title("Most differences between strong systems are within noise", loc="left")
    save(fig, "fig6_significance")


def main():
    print("Writing figures:")
    for f in [fig_model_comparison, fig_roc, fig_permutation_importance, fig_group_ablation, fig_asr, fig_significance]:
        try:
            f()
        except FileNotFoundError as e:
            print(f"  [skip] {f.__name__}: {e.filename} missing")


if __name__ == "__main__":
    main()
