"""
v3 figures: redraw using JANUARY-free DML outputs.

Figures produced:
  - fig1_dag.png/pdf      : DAG (no SCORE_JAN node)
  - fig2_dimension_forest.png/pdf : correlational β + sibling-adjusted ATE
  - fig3_feature_forest.png/pdf   : all 25 features ATE forest
  - fig4_hierarchy_en_v3.png/pdf : ordering diagram (NEW: 4 positive ATEs)
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "sans-serif",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110})


# --- Figure 1: DAG (no SCORE_JAN, no JANUARY) -------------------------------

def fig1_dag():
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    ax.axis("off")

    # Latent U
    U = (5.0, 5.0)
    fan = FancyBboxPatch((U[0]-1.6, U[1]-0.4), 3.2, 0.8,
                         boxstyle="round,pad=0.05",
                         facecolor="#fef3c7", edgecolor="#d97706", lw=1.5,
                         linestyle="--")
    ax.add_patch(fan)
    ax.text(U[0], U[1], "U (unmeasured)\nmotivation, ability, study habits",
            ha="center", va="center", fontsize=9, weight="bold")

    # Four SRL composites
    composites = [(1.4, 3.0, "Effort\nregulation"),
                  (3.6, 3.0, "Cognitive\nengagement"),
                  (5.8, 3.0, "Time\nmanagement"),
                  (8.0, 3.0, "Help\nseeking")]
    for x, y, label in composites:
        b = FancyBboxPatch((x-0.85, y-0.4), 1.7, 0.8,
                           boxstyle="round,pad=0.05",
                           facecolor="#bee3f8", edgecolor="#2d3748", lw=1.2)
        ax.add_patch(b)
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5)

    # Outcome Y
    Y_pos = (5.0, 1.0)
    b = FancyBboxPatch((Y_pos[0]-1.4, Y_pos[1]-0.4), 2.8, 0.8,
                       boxstyle="round,pad=0.05",
                       facecolor="#c6f6d5", edgecolor="#2f855a", lw=1.4)
    ax.add_patch(b)
    ax.text(Y_pos[0], Y_pos[1], "Y: final-exam score\n(5-point ordinal)",
            ha="center", va="center", fontsize=9, weight="bold")

    # Dashed red: U -> each composite, U -> Y
    for x, y, _ in composites:
        a = FancyArrowPatch((U[0], U[1]-0.4), (x, y+0.4),
                            arrowstyle="-|>", mutation_scale=12,
                            color="#c53030", lw=1.2, linestyle="--")
        ax.add_patch(a)
    a = FancyArrowPatch((U[0], U[1]-0.4), (Y_pos[0], Y_pos[1]+0.4),
                        arrowstyle="-|>", mutation_scale=12,
                        color="#c53030", lw=1.2, linestyle="--")
    ax.add_patch(a)

    # Solid black: each composite -> Y (treatment effect)
    for x, y, _ in composites:
        a = FancyArrowPatch((x, y-0.4), (Y_pos[0] + (x - 5.0)*0.4, Y_pos[1]+0.4),
                            arrowstyle="-|>", mutation_scale=12,
                            color="#000000", lw=1.4)
        ax.add_patch(a)

    # Legend
    legend_items = [
        mpatches.Patch(color="#c53030", label="Dashed red: links involving unmeasured U"),
        mpatches.Patch(color="#000000", label="Solid black: dimension → Y effects"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig("../figures/fig1_dag.png", bbox_inches="tight")
    fig.savefig("../figures/fig1_dag.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  fig1_dag written")


# --- Figure 2: correlational β + sibling-adjusted DML ATE (dimension forest) -

def fig2_dimension_forest():
    rq1 = pd.read_csv("results/rq1_dimension_dml.csv")
    labels = rq1["label"].tolist()
    n = len(labels)

    fig, ax = plt.subplots(figsize=(8.0, 4.0))

    y_top = np.arange(n) + 0.18
    y_bot = np.arange(n) - 0.18

    # correlational β
    beta = rq1["beta_adj"].values
    beta_se = rq1["beta_adj_se"].values
    ax.errorbar(beta, y_top, xerr=1.96*beta_se, fmt="s", color="#718096",
                ecolor="#a0aec0", capsize=3, label="Correlational β (HC3)")

    # DML ATE sibling-adjusted
    ate = rq1["ate_adj"].values
    se = rq1["ate_adj_se"].values
    ax.errorbar(ate, y_bot, xerr=1.96*se, fmt="o", color="#2b6cb0",
                ecolor="#63b3ed", capsize=3, label="Sibling-adjusted DML ATE")

    ax.axvline(0, color="#cbd5e0", lw=0.8, linestyle="--")
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Estimate (5-point achievement scale)")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig("../figures/fig2_dimension_forest.png", bbox_inches="tight")
    fig.savefig("../figures/fig2_dimension_forest.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  fig2_dimension_forest written")


# --- Figure 3: feature-level forest (all 25) -------------------------------

def fig3_feature_forest():
    rq2 = pd.read_csv("results/rq2_components_dml.csv")

    fam_palette = {
        "EFFORT_REGULATION":    "#2b6cb0",
        "COGNITIVE_ENGAGEMENT": "#dd6b20",
        "TIME_MANAGEMENT":      "#38a169",
        "HELP_SEEKING":         "#805ad5",
    }
    # sort within family by ATE
    rq2 = rq2.sort_values(["family", "ate"]).reset_index(drop=True)
    n = len(rq2)

    fig, ax = plt.subplots(figsize=(9.4, 8.4))
    for i, row in rq2.iterrows():
        color = fam_palette[row["family"]]
        marker = "o" if row["sig_within"] else "o"
        face = color if row["sig_within"] else "white"
        ax.errorbar(row["ate"], i, xerr=1.96*row["se"], fmt=marker,
                    color=color, markerfacecolor=face,
                    ecolor=color, capsize=2, markersize=6, alpha=0.85)
    ax.axvline(0, color="#cbd5e0", lw=0.8, linestyle="--")
    ax.set_yticks(range(n))
    ax.set_yticklabels(rq2["feature"].tolist(), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("DML ATE (5-point achievement scale)")

    handles = [mpatches.Patch(color=fam_palette[f], label=lab)
               for f, lab in [("EFFORT_REGULATION", "Effort regulation"),
                              ("COGNITIVE_ENGAGEMENT", "Cognitive engagement"),
                              ("TIME_MANAGEMENT", "Time management"),
                              ("HELP_SEEKING", "Help seeking")]]
    handles.append(mpatches.Patch(facecolor="white", edgecolor="black",
                                  label="Open marker: FDR-p ≥ .05"))
    # Place legend OUTSIDE the plot area to avoid overlap with the bottom indicators
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=9, frameon=True, edgecolor="#cbd5e0", facecolor="white",
              borderpad=0.6, labelspacing=0.5)
    fig.tight_layout()
    fig.savefig("../figures/fig3_feature_forest.png", bbox_inches="tight", dpi=150)
    fig.savefig("../figures/fig3_feature_forest.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  fig3_feature_forest written")


# --- Figure 4: ordering diagram (4 positive dimensions, magnitude axis) -----

def fig4_ordering():
    rq1 = pd.read_csv("results/rq1_dimension_dml.csv")
    rq1 = rq1.sort_values("ate_adj", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))

    n = len(rq1)
    y = np.arange(n)
    bars = ax.barh(y, rq1["ate_adj"], color="#bee3f8", edgecolor="#2b6cb0", height=0.55,
                   label="Sibling-adjusted ATE")
    ax.errorbar(rq1["ate_adj"], y,
                xerr=1.96 * rq1["ate_adj_se"], fmt="none",
                ecolor="#2b6cb0", capsize=3)

    # Also show sibling-free as overlaid markers
    ax.scatter(rq1["ate_free"], y, marker="D", color="#c53030", s=44, zorder=5,
               label="Sibling-free ATE")
    ax.errorbar(rq1["ate_free"], y, xerr=1.96*rq1["ate_free_se"], fmt="none",
                ecolor="#c53030", alpha=0.5, capsize=3)

    ax.set_yticks(y); ax.set_yticklabels(rq1["label"])
    ax.invert_yaxis()
    ax.axvline(0, color="#cbd5e0", lw=0.8, linestyle="--")
    ax.set_xlabel("Conditional ATE on 5-point achievement scale")
    ax.legend(loc="lower right", fontsize=9, frameon=False)

    fig.tight_layout()
    fig.savefig("../figures/fig4_ordering.png", bbox_inches="tight")
    fig.savefig("../figures/fig4_ordering.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  fig4_ordering written")


if __name__ == "__main__":
    fig1_dag()
    fig2_dimension_forest()
    fig3_feature_forest()
    fig4_ordering()
    print("\nAll figures done.")
