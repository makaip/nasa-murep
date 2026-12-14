"""Figs 17-20 with lines of best fit -> outputs/redo/figs_12-14/fig17..fig20.png (PNG only).

Chl-a vs a_CDOM(412), inside (red) vs outside (blue), same layout as scatterplots/pooled.py.
Pixels: daily, 2010-2019, depth >= 10 m, current monthly IF class (zones/iforest.npz), Chl > 0,
a_CDOM(412) >= 10^-3.5. Fit: OLS of log10 a_CDOM(412) on log10 Chl-a over ALL pixels (points drawn are
a 50k random sample per panel). p = two-sided t test of slope = 0 on pixel-days, which are strongly
autocorrelated; fig17-20_fits.json also has a block-bootstrap 95% CI of the slope (blocks =
month-years; days for May 2018).

Run from yucatan/experiments/redo:  python figs_12_14.py
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as ss

import common as c
import stats as st

sys.path.insert(0, str(c.YUCATAN_DIR / "experiments" / "visualization"))
from plot_style import nice_log_limits  # noqa: E402

OUT = c.OUT_DIR / "figs_12-14"
B, NMAX, CLIP = 2000, 50_000, 10 ** -3.5


def fit(x, y, block):
    _, blk = np.unique(block, return_inverse=True)
    U = blk.max() + 1
    S = np.stack([np.bincount(blk, minlength=U, weights=w) for w in (np.ones_like(x), x, y, x * x, y * y, x * y)], 1)

    def solve(S):
        n, sx, sy, sxx, syy, sxy = np.moveaxis(S, -1, 0)
        vx, vy, cv = sxx - sx ** 2 / n, syy - sy ** 2 / n, sxy - sx * sy / n
        b = cv / vx
        return b, sy / n - b * sx / n, cv ** 2 / (vx * vy)

    b, a, r2 = (float(v) for v in solve(S.sum(0)))
    n = x.size
    t = np.sqrt(r2 * (n - 2) / (1 - r2))
    W = np.random.default_rng(42).multinomial(U, np.full(U, 1 / U), B)
    bb = solve(W @ S)[0]
    return {"slope": b, "intercept": a, "r2": r2, "n": int(n), "p_naive": float(2 * ss.t.sf(t, n - 2)),
            "slope_ci95_block": [float(v) for v in np.percentile(bb, [2.5, 97.5])], "blocks": int(U)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P = st.pixel_table()
    L = st.labels_for("iforest")
    A, C = P["vals"]["a412"], P["vals"]["log10_chl"]
    ok = (L >= 0) & np.isfinite(C) & (A >= CLIP)
    la, lc, ins = np.log10(A[ok].astype(float)), C[ok].astype(float), L[ok] == 1
    my = np.broadcast_to(P["my"][:, None], ok.shape)[ok]
    day = np.broadcast_to(np.arange(P["T"])[:, None], ok.shape)[ok]
    mon = my % 12 + 1
    ups = (mon >= 5) & (mon <= 9)
    res = {}
    for fig_no, name, sel, blk in (("fig17", "May 2018", my == 8 * 12 + 4, day), ("fig18", "May-Sep 2010-2019", ups, my),
                                   ("fig19", "Oct-Apr 2010-2019", ~ups, my),
                                   ("fig20", "All months 2010-2019", np.ones(la.size, bool), my)):
        res[fig_no] = {"scope": name}
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
        drawn = []
        for ax, g, col, title in ((axes[0], ins, "red", "Inside Upwelling"), (axes[1], ~ins, "blue", "Outside Upwelling")):
            s = sel & g
            x, y = lc[s], la[s]
            f = res[fig_no][title.split()[0].lower()] = fit(x, y, blk[s])
            i = np.random.default_rng(42).choice(x.size, min(NMAX, x.size), replace=False)
            drawn.append((y[i], x[i]))
            ax.scatter(10 ** y[i], 10 ** x[i], c=col, alpha=0.8, s=20, linewidths=0.2, edgecolors="black", rasterized=True)
            xs = np.percentile(x, [0.05, 99.95])
            sign = "+" if f["intercept"] >= 0 else "-"
            ax.plot(10 ** (f["intercept"] + f["slope"] * xs), 10 ** xs, "--", color="black", lw=2,
                    label=rf"$\log_{{10}}a_{{\mathrm{{CDOM}}}}(412)={f['slope']:.3f}\,\log_{{10}}\mathrm{{Chl}}{sign}{abs(f['intercept']):.3f}$"
                          + f"\n$R^2$ = {f['r2']:.3f}, " + ("p < 0.001" if f["p_naive"] < 1e-3 else f"p = {f['p_naive']:.3f}")
                          + f", n = {f['n']:,}")
            ax.set(title=title, xscale="log", yscale="log", xlabel=r"$a_{\mathrm{CDOM}}$ 412 $(m^{-1})$")
            ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
        axes[0].set_ylabel("Chlorophyll-a (mg m$^{-3}$)")
        ya, xa = (np.concatenate([d[k] for d in drawn]) for k in (0, 1))
        axes[0].set_xlim(*nice_log_limits(*10 ** np.percentile(ya, [0.5, 99.5])))
        axes[0].set_ylim(*nice_log_limits(10 ** xa.min(), 10 ** xa.max()))
        fig.tight_layout()
        fig.savefig(OUT / f"{fig_no}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(fig_no, json.dumps(res[fig_no]), flush=True)
    json.dump(res, open(OUT / "fig17-20_fits.json", "w"), indent=1)


if __name__ == "__main__":
    main()
