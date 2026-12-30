"""Section 7.2. Export the combined power plot and the jump bounds for Table 2."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from simulate import ROOT
from summarize import ks_distance

DATA, FIG = ROOT/"data", ROOT/"figures"


def power(rates):
    families = [("Thomas", "Thomas", r"\sigma"), ("Matern cluster", "Matérn cluster", "R_c"),
                ("Matern II", "Matérn II", "h"), ("Lattice", "Perturbed square lattice", "j")]
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.7))
    fig.subplots_adjust(left=.10, right=.985, bottom=.16, top=.91, wspace=.20, hspace=.51)
    for ax, (model, title, symbol) in zip(axes.flat, families):
        part = rates[(rates.model == model) & (rates.calibration == "MC")]
        assert len(part) == 16 and (part.trials == 400).all()
        colors = ["#206496", "#b34533"]
        if model == "Thomas":
            colors.reverse()
        for (value, g), color, marker in zip(part.groupby("parameter"), colors, "os"):
            for name, style in [("Non-monotone", "-"), ("Monotone", "--")]:
                sample = g[g.regime == name].sort_values("n")
                label = f"${symbol}={value:.2f}$" if style == "-" else None
                ax.plot(sample.n, sample.rate, color=color, ls=style, marker=marker,
                        label=label, ms=4, lw=1.5)
        ax.axhline(.05, color="0.3", ls=":", lw=1)
        high = .1 if model == "Matern II" else 1.
        ax.set(xlim=(5,105), xticks=[10,25,50,100], ylim=(-.03*high,1.05*high),
               yticks=np.linspace(0, high, 5))
        ax.spines[["top","right"]].set_visible(False)
        ax.set_title(title, fontsize=10, pad=23)
        ax.legend(loc="lower center", bbox_to_anchor=(.5,.975), ncol=2, fontsize=9, frameon=False)
    fig.supxlabel("Window parameter n", y=.07, fontsize=10)
    fig.supylabel("Rejection probability", x=.008, fontsize=10)
    handles = [Line2D([], [], color="black", ls=ls, label=label)
               for ls,label in [("-", "Non-monotone"), ("--","Monotone"), (":","5% level")]]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(FIG/"power_combined.pdf")
    plt.close(fig)


def dense_table():
    trials = pd.read_csv(DATA/"synthetic_trials.csv.gz").query("phase=='dense'")
    rows = []
    for prefix, regime in [("M", "Monotone"), ("NM","Non-monotone")]:
        for lam, sub in trials.groupby("intensity"):
            y = sub[[prefix+str(i) for i in [1,2,3]]].to_numpy()
            row = dict(regime=regime, intensity=lam, mean_Y3=y[:,2].mean(),
                       Y3_equals_one=int((y[:,2] == 1).sum()))
            for label, x in zip(["Y1","Y2","Y3","sum"], [*y.T, y.sum(axis=1)]):
                row[label+"_KS"] = ks_distance(x)
                row[label+"_half_mass"] = np.unique(x, return_counts=True)[1].max()/(2*len(x))
            rows.append(row)
    pd.DataFrame(rows).to_csv(DATA/"dense_table.csv", index=False)


if __name__ == "__main__":
    rates = pd.read_csv(DATA/"rejections.csv")
    expected = pd.read_csv(DATA/"expected_rejections.csv")
    pd.testing.assert_frame_equal(rates, expected, rtol=1e-10, atol=1e-12)
    print("All 144 rejection rates agree with the archived simulations.")
    power(rates)
    dense_table()
