"""
This scrip[t computes the evaluation plots for the
reliability diagrams and risk-coverage curves.
"""

#####IMPORTS
import matplotlib
# drawing to files onlye
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from evaluation.metrics import reliability_bins, risk_coverage, platt_crossfit
############

def reliability_diagram(df, path, systems=None):
    """
    This fucntion computes one panel per system, with the accuracy per confidence bin
    and compares it to the diagonal.
    Points that are under the diagonal are overconfident and vice versa.
    Both the raw confidences and the platt-scaled versions are displayed in the same panel
    """
    d = df[(df["rep"] == 0) & df["top1_conf"].notna()]
    systems = systems or sorted(d["system"].unique())

    # Here, I compute one panel per system (side by side) and squeeze=False keeps axes 2-dim even for one system
    fig, axes = plt.subplots(1, len(systems), figsize=(4 * len(systems), 4), squeeze=False)
    for ax, s in zip(axes[0], systems):
        g = d[d["system"] == s]
        # I draw both versions of the confidence (from system + recalibrated)
        for conf, name, marker in [(g["top1_conf"], "raw", "o"), (platt_crossfit(g["top1_conf"], g["correct"]), "Platt", "s")]: # recalibraed and raw confidence
            # i get the accuracy per confidence bin and empty bins are dropped
            rb = reliability_bins(conf, g["correct"]).dropna()
            # x = mean confidence, y = actual accuracy per bin (circles = raw, squares=platt)
            ax.plot(rb["mean_conf"], rb["accuracy"], marker=marker, label=name)
            # diagonal
            ax.set(title=s, xlabel="confidence", ylabel="accuracy", xlim=(0,1), ylim=(0,1))
            ax.legend()
            fig.tight_layout()
            # dpi = print quality
            fig.savefig(path, dpi=150)
            plt.close(fig)

def risk_coverage_plot(df, path, systems=None):
    """
    computes the plot for selective accuracy vs coverage of all systems in one.
    one reads it to the left and a good system's accuracy should rise.
    the higher the curve, the better the confidence ranks its own errors
    """
    # i get the first repetition and only materials with a confidence score
    d = df[(df["rep"] == 0) & df["top1_conf"].notna()]
    # i get the systems
    systems = systems or sorted(d["system"].unique())

    fig, ax = plt.subplots(figsize=(6, 4))
    # i plot one curve per system
    for s in systems:
        g= d[d["system"] == s]
        # i get the accuracy fo every possible coverage level
        rc = risk_coverage(g["top1_conf"], g["correct"])
        # x = share decidec auto, y = their accuracy
        ax.plot(rc["coverage"], rc["selective_accuracy"], label=s)
        ax.set(xlabel="coverage (share decided automatically)", ylabel="accuracy of automatic decisions", xlim=(0,1), ylim=(0,1))
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig) # to free memory