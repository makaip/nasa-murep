"""Chl-a vs CDOM scatter plots, log-log, with OLS fits (for Zack's question, 12-13).

  * chl_vs_cdom_slope_loglog.png : S275-295 and S300-600 vs Chl-a
  * chl_vs_a412_loglog.png       : a_CDOM(412) vs Chl-a (comparison)
PNG only (no PDF).

Same pixels as figures.scatter(): daily deep (>= 10 m) pixels 2010-2019, labelled by the
isolation-forest month-year zone map (unclassified dropped), Chl > 0, CDOM value > 0;
the a_CDOM(412) panel also drops a_CDOM < 10^-3.5, as in the paper's scatter.
Fit: OLS of log10(y) on log10(Chl-a) using ALL points (pooled, inside, outside).
Points drawn: random subsample of 15k per class (display only).
Writes PNGs + chl_cdom_fits.json (PNG only) to outputs/redo/figs.

Run from yucatan/experiments/redo:  python chl_cdom_scatter.py
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import common as c  # noqa: E402
import stats as st  # noqa: E402

warnings.filterwarnings("ignore")
plt.rcParams.update({"axes.grid": False, "font.size": 10})
RNG = np.random.default_rng(0)
IN_C, OUT_C = "#c0392b", "#2e6db4"
A412_CLIP = 10 ** -3.5
LABEL = {"a412": r"$a_{\mathrm{CDOM}}(412)$ (m$^{-1}$)",
         "s275": r"$S_{275-295}$ (nm$^{-1}$)",
         "s300": r"$S_{300-600}$ (nm$^{-1}$)"}


def ols(x, y):
    """OLS y = a + b x on float64 sums. Returns slope, intercept, R^2, Pearson r, n."""
    x = x.astype(np.float64); y = y.astype(np.float64)
    n = x.size
    mx, my = x.mean(), y.mean()
    dx, dy = x - mx, y - my
    sxx, syy, sxy = (dx * dx).sum(), (dy * dy).sum(), (dx * dy).sum()
    b = sxy / sxx
    r = sxy / np.sqrt(sxx * syy)
    return {"slope": float(b), "intercept": float(my - b * mx), "r2": float(r * r),
            "pearson_r": float(r), "n": int(n)}


def panel(ax, lchl, ly, ins, key):
    res = {}
    for name, sel in (("pooled", np.ones(lchl.size, bool)), ("inside", ins), ("outside", ~ins)):
        res[name] = ols(lchl[sel], ly[sel])
    for inside, color in ((False, OUT_C), (True, IN_C)):
        idx = np.where(ins == inside)[0]
        pick = RNG.choice(idx, min(15_000, idx.size), replace=False)
        ax.scatter(10 ** lchl[pick], 10 ** ly[pick], s=2, alpha=0.25, color=color,
                   linewidths=0, rasterized=True)
    xs = np.linspace(np.percentile(lchl, 0.5), np.percentile(lchl, 99.5), 50)
    for name, color, ls in (("pooled", "black", "-"), ("inside", IN_C, "--"), ("outside", OUT_C, "--")):
        f = res[name]
        ax.plot(10 ** xs, 10 ** (f["intercept"] + f["slope"] * xs), color=color, ls=ls, lw=1.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Chl-a (mg m$^{-3}$)")
    ax.set_ylabel(LABEL[key])
    lines = []
    for name, lab in (("pooled", "All"), ("inside", "Inside"), ("outside", "Outside")):
        f = res[name]
        lines.append(f"{lab}: slope={f['slope']:.3f}, $R^2$={f['r2']:.2f}, n={f['n']:,}")
    # Stats box in the empty corner: bottom left for a falling relation, top left for a rising one.
    falling = res["pooled"]["slope"] < 0
    ax.text(0.03, 0.03 if falling else 0.97, "\n".join(lines), transform=ax.transAxes,
            va="bottom" if falling else "top", fontsize=8.5,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    ax.set_xlim(10 ** -1.75, 10 ** 1.25)
    return res


def legend(ax, loc):
    ax.legend(handles=[Line2D([], [], color="black", lw=1.6, label="Line of best fit, all pixels"),
                       Line2D([], [], color=IN_C, ls="--", lw=1.6, marker="o", ms=4, label="Inside (IF upwelling)"),
                       Line2D([], [], color=OUT_C, ls="--", lw=1.6, marker="o", ms=4, label="Outside")],
              loc=loc, frameon=False, fontsize=8.5)


def save(fig, name):
    fig.savefig(c.FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    P = st.pixel_table()
    L = st.labels_for("iforest")
    lchl = P["vals"]["log10_chl"]
    base = np.isfinite(lchl) & (L >= 0)
    out = {}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, key in zip(axes, ("s275", "s300")):
        v = P["vals"][key]
        ok = base & np.isfinite(v) & (v > 0)
        out[key] = panel(ax, lchl[ok], np.log10(v[ok]), L[ok] == 1, key)
        print(key, json.dumps(out[key]), flush=True)
        ax.set_ylim(bottom=10 ** -2)
    legend(axes[1], "upper right")
    fig.suptitle("CDOM spectral slope vs Chl-a, 2010-2019 daily pixels, depth $\\geq$ 10 m "
                 "(lines of best fit on log-log values)")
    fig.tight_layout()
    save(fig, "chl_vs_cdom_slope_loglog")

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    v = P["vals"]["a412"]
    ok = base & np.isfinite(v) & (v >= A412_CLIP)
    out["a412"] = panel(ax, lchl[ok], np.log10(v[ok]), L[ok] == 1, "a412")
    print("a412", json.dumps(out["a412"]), flush=True)
    ax.set_ylim(bottom=10 ** -2.75)   # same lower bound as the paper's a_CDOM scatter
    legend(ax, "lower right")
    ax.set_title("$a_{\\mathrm{CDOM}}(412)$ vs Chl-a (line of best fit on log-log values)")
    fig.tight_layout()
    save(fig, "chl_vs_a412_loglog")

    json.dump(out, open(c.FIG_DIR / "chl_cdom_fits.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
