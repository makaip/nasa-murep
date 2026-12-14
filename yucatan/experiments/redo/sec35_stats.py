"""Numbers asked for by the section 3.5 draft comment -> outputs/redo/sec35_stats.{md,json}.

  1. inside-vs-outside medians of a_CDOM(412), S275-295, S300-600 at the same Chl-a
     (log10 Chl-a bins 0.2 wide; May-Sep pooled and all months), IF class
  2. May-Sep inside-vs-outside medians for every year, IF class and -1 sigma monthly class
  3. month-year medians, to check values that were read off the violin images
  4. figs/chl_binned_medians.png (PNG only)

Pixels: as in chl_cdom_scatter.py (daily, depth >= 10 m, 2010-2019, labelled by their month-year
zone map, unclassified dropped), here as ONE common set for all variables: Chl > 0,
a_CDOM(412) >= 10^-3.5, both slopes finite. Part 3 also gives the medians with the violin
script's own filters and +-3 SD trim.

Point medians are exact. CIs: month-year block bootstrap (B = 2000, as paper_stats.py) on
medians from 4000-bin histograms.

Run from yucatan/experiments/redo:  python sec35_stats.py
"""

import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common as c  # noqa: E402
import stats as st  # noqa: E402

warnings.filterwarnings("ignore")
NB, B, SEED = 4000, 2000, 42
A412_CLIP = 10 ** -3.5
FINE, PER_COARSE = 0.05, 4          # 0.05-dex bins; 4 of them = one 0.2-dex bin
MIN_IN = 1000
MAYSEP = [5, 6, 7, 8, 9]
NK = len(c.YEARS) * 12
KEYS = [(y, m) for y in c.YEARS for m in c.MONTHS]
SCOPES = {"May-Sep": [k for k, (_, m) in enumerate(KEYS) if m in MAYSEP], "All months": list(range(NK))}
CDOM = ["a412", "s275", "s300"]
NAME = {"a412": "a_CDOM(412) (m^-1)", "s275": "S275-295 (nm^-1)", "s300": "S300-600 (nm^-1)",
        "log10_chl": "log10 Chl-a (mg m^-3)"}
TEX = {"a412": r"$a_{\mathrm{CDOM}}(412)$ (m$^{-1}$)", "s275": r"$S_{275-295}$ (nm$^{-1}$)",
       "s300": r"$S_{300-600}$ (nm$^{-1}$)"}
DEC = {"a412": 4, "s275": 5, "s300": 5, "log10_chl": 3}
IN_C, OUT_C = "#c0392b", "#2e6db4"


def fwd(key, v):
    return np.log10(v) if key == "a412" else v


def back(key, t):
    return 10 ** t if key == "a412" else t


def boot_weights(U):
    rng = np.random.default_rng(SEED)
    ii = rng.integers(0, U, (B, U))
    W = np.zeros((B, U))
    np.add.at(W, (np.repeat(np.arange(B), U), ii.ravel()), 1)
    return W


def hmed(h, key, edges):
    """Median from histogram(s) (..., NB), linear inside the bin; NaN when empty."""
    lo, hi = edges
    cum = np.cumsum(h, axis=-1, dtype=np.float64)
    n = cum[..., -1:]
    i = np.minimum((cum < 0.5 * n).sum(axis=-1, keepdims=True), NB - 1)
    prev = np.where(i > 0, np.take_along_axis(cum, np.maximum(i - 1, 0), -1), 0.0)
    hb = np.take_along_axis(np.asarray(h, dtype=np.float64), i, -1)
    frac = np.where(hb > 0, (0.5 * n - prev) / np.where(hb > 0, hb, 1), 0.5)
    return np.where(n > 0, back(key, lo + (i + frac) * (hi - lo) / NB), np.nan)[..., 0]


def ci(x):
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if x.size else None


def wmean(v, w):
    """Weighted mean over axis 0, ignoring NaN entries."""
    ok = np.isfinite(v)
    return np.where(ok, v * w, 0).sum(0) / np.where(ok, w, 0).sum(0)


def hist_edges(t):
    lo, hi = np.percentile(t[::50], [1e-3, 100 - 1e-3])
    pad = 0.01 * (hi - lo)
    return lo - pad, hi + pad


def hist_index(t, edges):
    lo, hi = edges
    return np.clip(((t - lo) / (hi - lo) * NB).astype(np.int64), 0, NB - 1)


# --------------------------------------------------------------------------- 1. binned
def binned(key, v, hb, edges, cbin, cb0, ncb, ins, my, ks, width, max_err):
    """Per-Chl-bin medians and differences for one variable, one scope, one bin width."""
    H = np.bincount(((ins * NK + my) * ncb + cbin) * NB + hb, minlength=2 * NK * ncb * NB
                    ).reshape(2, NK, ncb, NB)[:, ks]
    scope = np.isin(my, ks)
    W = boot_weights(len(ks))
    rows, bd, bp, bn = [], [], [], []
    for j in range(ncb):
        if H[1, :, j].sum() < MIN_IN:
            continue
        s = scope & (cbin == j)
        mi, mo = float(np.median(v[s & (ins == 1)])), float(np.median(v[s & (ins == 0)]))
        for g, m in ((1, mi), (0, mo)):
            max_err.append(abs(hmed(H[g, :, j].sum(0), key, edges) / m - 1))
        bi, bo = hmed(W @ H[1, :, j], key, edges), hmed(W @ H[0, :, j], key, edges)
        bd.append(bi - bo); bp.append(100 * (bi / bo - 1)); bn.append(W @ H[1, :, j].sum(-1))
        rows.append({"lo": (j + cb0) * width, "hi": (j + cb0 + 1) * width,
                     "n_in": int(H[1, :, j].sum()), "n_out": int(H[0, :, j].sum()),
                     "month_years_in": int((H[1, :, j].sum(-1) > 0).sum()),
                     "median_in": mi, "median_out": mo, "diff": mi - mo, "pct": 100 * (mi / mo - 1),
                     "diff_ci": ci(bd[-1]), "pct_ci": ci(bp[-1])})
    n = np.array([r["n_in"] for r in rows], float)
    bd, bp, bn = np.array(bd), np.array(bp), np.array(bn)
    pos = [r for r in rows if r["diff_ci"][0] > 0]
    neg = [r for r in rows if r["diff_ci"][1] < 0]
    return {"bins": rows, "summary": {
        "n_bins": len(rows), "n_in": int(n.sum()),
        "n_in_covered_frac": float(n.sum() / H[1].sum()),
        "diff": float(wmean(np.array([r["diff"] for r in rows]), n)), "diff_ci": ci(wmean(bd, bn)),
        "pct": float(wmean(np.array([r["pct"] for r in rows]), n)), "pct_ci": ci(wmean(bp, bn)),
        "bins_ci_above_0": len(pos), "bins_ci_below_0": len(neg),
        "bins_ci_incl_0": len(rows) - len(pos) - len(neg),
        "bins_diff_pos": int(sum(r["diff"] > 0 for r in rows)),
        "bins_diff_neg": int(sum(r["diff"] < 0 for r in rows))}}


# --------------------------------------------------------------------------- 2. per year
def yearly(key, v, hb, edges, z, my):
    H = np.zeros((2, NK, NB), np.int64)
    for g in (0, 1):
        s = z == g
        H[g] = np.bincount(my[s] * NB + hb[s], minlength=NK * NB).reshape(NK, NB)
    W = boot_weights(5)
    out = {}
    for y in c.YEARS:
        ks = [(y - c.YEARS[0]) * 12 + m - 1 for m in MAYSEP]
        s = np.isin(my, ks)
        x, o = v[s & (z == 1)], v[s & (z == 0)]
        r = {"n_in": int(x.size), "n_out": int(o.size),
             "months_with_class": [m for m, k in zip(MAYSEP, ks) if H[1, k].sum() > 0],
             "median_in": float(np.median(x)) if x.size else None,
             "median_out": float(np.median(o)) if o.size else None, "diff": None, "diff_ci": None}
        if x.size and o.size:
            r["diff"] = r["median_in"] - r["median_out"]
            r["diff_ci"] = ci(hmed(W @ H[1, ks], key, edges) - hmed(W @ H[0, ks], key, edges))
        out[y] = r
    return out


# --------------------------------------------------------------------------- 3. violin checks
def trim(x):
    mu, sd = x.mean(), x.std()
    return x[(x >= mu - 3 * sd) & (x <= mu + 3 * sd)]


def month_year_medians(P, L, meta):
    """May-Sep month-year medians, common-set pixels and violin-script pixels."""
    v = P["vals"]
    bbox = c.bbox_mask(meta).ravel()[P["deep_idx"]]
    out = []
    for k in SCOPES["May-Sep"]:
        days = np.where(P["my"] == k)[0]
        z = L[days]
        a = {q: v[q][days].astype(np.float64) for q in CDOM + ["log10_chl"]}
        slopes = np.isfinite(a["s275"]) & np.isfinite(a["s300"])
        com = (z >= 0) & slopes & np.isfinite(a["log10_chl"]) & (a["a412"] >= A412_CLIP)
        # violin script: inside = class 1, outside = every other deep pixel in the bbox
        vio = bbox[None] & slopes & np.isfinite(a["a412"])
        row = {"year": KEYS[k][0], "month": KEYS[k][1], "n_in": int((com & (z == 1)).sum()),
               "n_out": int((com & (z == 0)).sum())}
        for q in CDOM:
            xi, xo = a[q][com & (z == 1)], a[q][com & (z == 0)]
            vi, vo = a[q][vio & (z == 1)], a[q][vio & (z != 1)]
            row[q] = {"median_in": float(np.median(xi)) if xi.size else None,
                      "median_out": float(np.median(xo)) if xo.size else None,
                      "violin_in": float(np.median(trim(vi))) if vi.size > 1 else None,
                      "violin_out": float(np.median(trim(vo))) if vo.size > 1 else None}
        out.append(row)
    return out


# --------------------------------------------------------------------------- output
def f(x, key, sign=False):
    return "-" if x is None else f"{x:{'+' if sign else ''}.{DEC[key]}f}"


def fci(x, key):
    return "-" if x is None else f"[{f(x[0], key, True)}, {f(x[1], key, True)}]"


def pci(x):
    return f"[{x[0]:+.1f}, {x[1]:+.1f}]"


def write_md(R):
    o = ["# Section 3.5 statistics: inside vs outside at the same Chl-a", "",
         "Generated by `yucatan/experiments/redo/sec35_stats.py`.", "",
         f"Daily pixels 2010-2019, depth >= 10 m, IF monthly month-year class (90th percentile, SST z < -0.5, "
         f"SSL z < 1.0, gates over >= 10 m pixels). Common pixel set for every variable: Chl-a > 0, "
         f"a_CDOM(412) >= 10^-3.5 m^-1, both slopes finite, unclassified dropped "
         f"({R['n_in']:,} inside, {R['n_out']:,} outside, all months).", "",
         f"Point medians are exact. 95% CIs are a month-year block bootstrap (B = {B}) on {NB}-bin histogram "
         f"medians (largest histogram-vs-exact median error in section 1: {100 * R['max_hist_err']:.3f}%). "
         "diff = inside minus outside.", "", "## 1. Medians in Chl-a bins (IF class)", "",
         f"log10(Chl-a) bins 0.2 wide, kept when they hold >= {MIN_IN} inside pixels. "
         "Summary = mean of the per-bin differences weighted by the inside count "
         "(weights are recomputed in each bootstrap draw).", "", "### Summary", "",
         "| Months | Variable | Weighted diff [95% CI] | Weighted % diff [95% CI] | Bins | CI above 0 | CI below 0 | CI includes 0 |",
         "|---|---|---|---|---|---|---|---|"]
    for sc in SCOPES:
        for q in CDOM:
            s = R["binned"][sc][q]["summary"]
            o.append(f"| {sc} | {NAME[q]} | {f(s['diff'], q, True)} {fci(s['diff_ci'], q)} | {s['pct']:+.1f}% "
                     f"{pci(s['pct_ci'])} | {s['n_bins']} | {s['bins_ci_above_0']} | {s['bins_ci_below_0']} | "
                     f"{s['bins_ci_incl_0']} |")
    o += ["", "### Check with narrower bins (0.05 wide)", "",
          "Within a 0.2-wide bin the inside pixels can still sit at higher Chl-a than the outside ones, which "
          "by itself raises a_CDOM(412) and lowers the slopes. Narrower bins remove most of that.", "",
          "| Months | Variable | Weighted diff [95% CI] | Weighted % diff [95% CI] | Bins | CI above 0 | CI below 0 | CI includes 0 |",
          "|---|---|---|---|---|---|---|---|"]
    for sc in SCOPES:
        for q in CDOM:
            s = R["binned_fine"][sc][q]["summary"]
            o.append(f"| {sc} | {NAME[q]} | {f(s['diff'], q, True)} {fci(s['diff_ci'], q)} | {s['pct']:+.1f}% "
                     f"{pci(s['pct_ci'])} | {s['n_bins']} | {s['bins_ci_above_0']} | {s['bins_ci_below_0']} | "
                     f"{s['bins_ci_incl_0']} |")
    for sc in SCOPES:
        for q in CDOM:
            o += ["", f"### {sc}: {NAME[q]}", "",
                  "| log10 Chl-a bin | Chl-a (mg m^-3) | n inside | n outside | Median inside | Median outside | Diff [95% CI] | % diff [95% CI] |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in R["binned"][sc][q]["bins"]:
                o.append(f"| {r['lo']:.1f} to {r['hi']:.1f} | {10 ** r['lo']:.2f}-{10 ** r['hi']:.2f} | {r['n_in']:,} | "
                         f"{r['n_out']:,} | {f(r['median_in'], q)} | {f(r['median_out'], q)} | {f(r['diff'], q, True)} "
                         f"{fci(r['diff_ci'], q)} | {r['pct']:+.1f}% {pci(r['pct_ci'])} |")
    o += ["", "## 2. May-Sep medians for each year", "",
          "Not matched on Chl-a. The CI resamples that year's 5 month-years, so with 5 blocks it is only a rough "
          "range. 'Months' lists the May-Sep months that have inside pixels."]
    for meth, lab in (("iforest", "IF class"), ("sigma", "-1 sigma monthly class")):
        for q in CDOM + ["log10_chl"]:
            o += ["", f"### {lab}: {NAME[q]}", "",
                  "| Year | Months | n inside | n outside | Median inside | Median outside | Diff [95% CI] |",
                  "|---|---|---|---|---|---|---|"]
            for y, r in R["yearly"][meth][q].items():
                o.append(f"| {y} | {','.join(map(str, r['months_with_class'])) or 'none'} | {r['n_in']:,} | {r['n_out']:,} | "
                         f"{f(r['median_in'], q)} | {f(r['median_out'], q)} | {f(r['diff'], q, True)} {fci(r['diff_ci'], q)} |")
    o += ["", "## 3. Check of the values read off the violin images (IF class)", "",
          "'Violin' columns repeat the violin script's own filters (no Chl-a filter, negative a_CDOM kept, bbox, "
          "mean +- 3 SD trim), so they are the median bars that the current violins draw.", "",
          "| Month | Variable | Inside | Outside | Violin inside | Violin outside | Inside vs outside |",
          "|---|---|---|---|---|---|---|"]
    MY = R["month_years"]
    want = [(2012, 5, "a412"), (2012, 5, "s275")] + [(2018, m, q) for q in ("s275", "s300") for m in MAYSEP]
    for y, m, q in want:
        r = next(x for x in MY if (x["year"], x["month"]) == (y, m))[q]
        rel = "no class" if r["median_in"] is None else ("higher" if r["median_in"] > r["median_out"] else "lower")
        o.append(f"| {c.MONTH_NAMES[m - 1]} {y} | {NAME[q]} | {f(r['median_in'], q)} | {f(r['median_out'], q)} | "
                 f"{f(r['violin_in'], q)} | {f(r['violin_out'], q)} | {rel} |")
    o += ["", "All May-Sep month-years 2010-2019:", ""]
    for q, hi in (("a412", True), ("s275", False), ("s300", False)):
        has = [x for x in MY if x[q]["median_in"] is not None]
        exc = [x for x in has if (x[q]["median_in"] > x[q]["median_out"]) != hi]
        ex = "; ".join(f"{c.MONTH_NAMES[x['month'] - 1]} {x['year']} ({f(x[q]['median_in'], q)} vs "
                       f"{f(x[q]['median_out'], q)}, n inside {x['n_in']:,})" for x in exc) or "none"
        o.append(f"- {NAME[q]}: inside {'higher' if hi else 'lower'} in {len(has) - len(exc)} of {len(has)} "
                 f"month-years that have a class. Exceptions: {ex}.")
    (c.OUT_DIR / "sec35_stats.md").write_text("\n".join(o) + "\n", encoding="utf-8")


def figure(R):
    plt.rcParams.update({"axes.grid": False, "font.size": 10})
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.2), sharex=True, height_ratios=[2.2, 1])
    for j, q in enumerate(CDOM):
        b = R["binned"]["May-Sep"][q]["bins"]
        x = np.array([(r["lo"] + r["hi"]) / 2 for r in b])
        for g, col, lab in (("median_out", OUT_C, "Outside"), ("median_in", IN_C, "Inside (IF upwelling)")):
            ax[0, j].plot(x, [r[g] for r in b], "o-", color=col, ms=5, lw=1.6, label=lab)
        if q == "a412":
            ax[0, j].set_yscale("log")
        ax[0, j].set_ylabel(TEX[q])
        pct = np.array([r["pct"] for r in b])
        e = np.array([r["pct_ci"] for r in b]).T
        ax[1, j].vlines(x, e[0], e[1], color="black", lw=1.4)
        ax[1, j].plot(x, pct, "o", color="black", ms=4)
        ax[1, j].axhline(0, color="gray", lw=0.9)
        ax[1, j].set_ylabel("Inside $-$ outside (%)")
        ax[1, j].set_xlabel(r"$\log_{10}$ Chl-a (mg m$^{-3}$), bin center")
    ax[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("Medians at the same Chl-a, May-Sep 2010-2019, depth $\\geq$ 10 m "
                 "(lower row: difference with 95% block-bootstrap CI)")
    fig.tight_layout()
    fig.savefig(c.FIG_DIR / "chl_binned_medians.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    P = st.pixel_table()
    _, meta = c.load_stacks()
    L, Ls = st.labels_for("iforest"), st.labels_for("sigma")
    V = P["vals"]
    ok = (L >= 0) & (V["a412"] >= A412_CLIP)
    for q in ("log10_chl", "s275", "s300"):
        ok &= np.isfinite(V[q])
    my = np.broadcast_to(P["my"][:, None], L.shape)[ok].astype(np.int64)
    ins, zs = L[ok].astype(np.int64), Ls[ok]
    lc = V["log10_chl"][ok].astype(np.float64)
    R = {"n_in": int((ins == 1).sum()), "n_out": int((ins == 0).sum()), "bin_width": FINE * PER_COARSE,
         "bootstrap_B": B, "binned": {s: {} for s in SCOPES}, "binned_fine": {s: {} for s in SCOPES},
         "yearly": {"iforest": {}, "sigma": {}}}
    print(f"pixels in {R['n_in']:,} out {R['n_out']:,}  {time.time() - t0:.0f}s", flush=True)
    fb = np.floor(lc / FINE).astype(np.int64)
    cb = fb // PER_COARSE
    err = []
    for q in CDOM + ["log10_chl"]:
        v = V[q][ok].astype(np.float64)
        t = fwd(q, v)
        edges = hist_edges(t)
        hb = hist_index(t, edges)
        if q in CDOM:
            for sc, ks in SCOPES.items():
                for name, b, w in (("binned", cb, FINE * PER_COARSE), ("binned_fine", fb, FINE)):
                    R[name][sc][q] = binned(q, v, hb, edges, b - b.min(), int(b.min()), int(np.ptp(b)) + 1,
                                            ins, my, ks, w, err)
                print(q, sc, json.dumps(R["binned"][sc][q]["summary"]), f"{time.time() - t0:.0f}s", flush=True)
        for meth, z in (("iforest", ins), ("sigma", zs)):
            R["yearly"][meth][q] = yearly(q, v, hb, edges, z, my)
    R["max_hist_err"] = float(max(err))
    R["month_years"] = month_year_medians(P, L, meta)
    R["runtime_s"] = round(time.time() - t0)
    json.dump(R, open(c.OUT_DIR / "sec35_stats.json", "w"), indent=1)
    write_md(R)
    figure(R)
    print("done", R["runtime_s"], "s")


if __name__ == "__main__":
    main()
