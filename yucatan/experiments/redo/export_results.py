"""Export every number used in the paper / emails to tidy CSVs + README.md in yucatan/results/.

Reads saved outputs only (no analysis is rerun); class areas per map are counted from the cached zone maps.
Run from yucatan/experiments/redo:  python export_results.py
"""
import json
from datetime import datetime

import pandas as pd

import common as c

RES = c.YUCATAN_DIR / "results"
SRC = {"paper": c.OUT_DIR / "depth10_stats" / "paper_stats.json", "sec35": c.OUT_DIR / "sec35_stats.json",
       "pooled_fits": c.FIG_DIR / "chl_cdom_fits.json", "fig_fits": c.OUT_DIR / "figs_12-14" / "fig17-20_fits.json",
       "if_info": c.CACHE_DIR / "iforest_info.json", "zones_if": c.ZONE_DIR / "iforest.npz",
       "zones_sigma": c.ZONE_DIR / "sigma.npz"}
SCRIPT = {"paper": "rerun_10m/paper_stats_10m.py", "sec35": "redo/sec35_stats.py",
          "pooled_fits": "redo/chl_cdom_scatter.py", "fig_fits": "redo/figs_12_14.py", "if_info": "redo/iforest.py",
          "zones_if": "redo/iforest.py", "zones_sigma": "redo/sigma.py"}
J = {k: json.load(open(p)) for k, p in SRC.items() if p.suffix == ".json"}
P, S = J["paper"], J["sec35"]
CLS = {"iforest": "IF", "sigma": "-1 sigma"}
VAR = {"a412": ("aCDOM412", "m^-1"), "s275": ("S275-295", "nm^-1"), "s300": ("S300-600", "nm^-1"),
       "log10_chl": ("log10_chl_a", "log10(mg m^-3)")}
MN = dict(zip(map(str, c.MONTHS), c.MONTH_NAMES))
DEEP = P["if_zone_counts"]["deep_pixels"]
index = []


def save(name, rows, src, what, used):
    df = pd.DataFrame(rows)
    if "source_script" not in df:      # multi-source tables set it per row
        df["source_script"] = " + ".join("experiments/" + SCRIPT[s] for s in src)
    for col in df:      # keep counts as integers when some rows are empty
        if df[col].dtype == float and (col.startswith("n_") or col.endswith("_px")):
            df[col] = df[col].astype("Int64")
    df.to_csv(RES / name, index=False, float_format="%.6g", lineterminator="\n")
    run = ", ".join(sorted({datetime.fromtimestamp(SRC[s].stat().st_mtime).strftime("%Y-%m-%d") for s in src}))
    index.append((name, what, used, ", ".join(f"`{SCRIPT[s]}`" for s in src), run, len(df)))


def ci(x):
    return (None, None) if x is None else tuple(x)


def in_out(cls, table, scope):
    for v, rows in table.items():
        for m, r in rows.items():
            i, o, d = r["in"], r["out_b"], r["diff_out_b"]      # out_b: deep (>= 10 m) pixels not in the class
            lo, hi = ci(d.get("median_diff_ci95"))
            has = i["n"] > 0
            yield {"class": CLS[cls], "years": scope, "month": MN.get(m, m), "variable": VAR[v][0], "unit": VAR[v][1],
                   "n_inside": i["n"], "median_inside": i["median"], "q1_inside": i["q1"], "q3_inside": i["q3"],
                   "n_outside": o["n"], "median_outside": o["median"], "q1_outside": o["q1"], "q3_outside": o["q3"],
                   "median_diff_in_minus_out": d["median_diff_in_minus_out"] if has else None,
                   "diff_ci95_low": lo, "diff_ci95_high": hi, "cliffs_delta": d["cliffs_delta_in_vs_out"]}


def main():
    RES.mkdir(exist_ok=True)
    # 1. shares and areas
    zones = {k: c.load_zones(k)[0] for k in CLS}
    area = [{"class": CLS[k], "year": y, "month": c.MONTH_NAMES[m - 1], "class_px": int((g == 1).sum()),
             "pct_of_deep_pixels": 100 * int((g == 1).sum()) / DEEP,
             "source_script": "experiments/" + SCRIPT["zones_if" if k == "iforest" else "zones_sigma"]} for k in CLS for (y, m), g in zones[k].items()]
    A = pd.DataFrame(area)
    save("class_area_by_month_year.csv", area, ["zones_if", "zones_sigma"],
         f"Class area of each of the 120 monthly maps, IF and -1 sigma (% of the {DEEP:,} pixels >= 10 m deep)",
         "Figs 7, 8; IF class maps in the supplement; Table 2")
    f = A[A["class"] == "IF"]
    ms = f.month.isin(["May", "Jun", "Jul", "Aug", "Sep"])
    cal = f.groupby("month").pct_of_deep_pixels.mean()
    top = f.loc[f.pct_of_deep_pixels.idxmax()]
    corr = P["corr_a412_chl"]["iforest"]
    pdm = P["violins_iforest_pooled"]["a412"]["May-Sep"]
    al = corr["all months (Fig 18)"]
    sg = P["sigma_share"]

    def share(a):
        return 100 * a["in"]["n"] / (a["in"]["n"] + a["out_b"]["n"])
    save("class_pixel_share.csv", [dict(zip(("class", "quantity", "value_pct", "denominator", "source_script"),
        r + ("experiments/" + SCRIPT["zones_if" if "map" in r[1] or "mean over" in r[1] else "paper"],))) for r in (
        ("IF", "Mean of all 120 monthly maps", f.pct_of_deep_pixels.mean(), "pixels >= 10 m"),
        ("IF", "Mean of the 50 May-Sep monthly maps", f[ms].pct_of_deep_pixels.mean(), "pixels >= 10 m"),
        ("IF", f"Highest calendar-month mean over 10 years ({cal.idxmax()})", cal.max(), "pixels >= 10 m"),
        ("IF", f"Highest single monthly map ({top.month} {top.year})", top.pct_of_deep_pixels, "pixels >= 10 m"),
        ("IF", "Daily pixels inside the class, all months", share(al), "daily pixels >= 10 m with aCDOM412 >= 10^-3.5 and Chl-a > 0"),
        ("IF", "Daily pixels inside the class, May-Sep", share(pdm), "daily pixels >= 10 m with aCDOM412 > 0"),
        ("-1 sigma", "Weekly rule (week-of-year climatology 2010-2019)", sg["old_weekly_climatology_depth10"], "pixel-weeks >= 10 m"),
        ("-1 sigma", "Weekly rule, old version with no depth mask", sg["old_weekly_climatology_nodepth"], "pixel-weeks, whole grid"),
        ("-1 sigma", "Monthly rule (per month-year)", sg["redo_monthly_rule_pct_of_classified_deep_pixel_months"],
         "classified pixel-months >= 10 m"))], ["paper", "zones_if"],
         "Share of pixels in each class", "Abstract, Secs 2 and 3.2, Figs 6, 7; email answer on the upwelling pixel percentage")

    # 2-3. inside vs outside
    base = "n (pixel-days), median, quartiles, inside minus outside, 95% CI, Cliff's delta"
    save("inside_outside_pooled_2010_2019.csv",
         [r for k in ("sigma", "iforest") for r in in_out(k, P[f"violins_{k}_pooled"], "2010-2019")], ["paper"],
         f"Inside vs outside by calendar month and May-Sep, both classes: {base}", "Sec 3.4, Fig 12")
    save("inside_outside_IF_2018.csv", in_out("iforest", P["violins_iforest_2018"], "2018"), ["paper"],
         f"Same for the IF class in 2018 (one month of one year has no CI): {base}", "Sec 3.4, Figs 13-16")

    # 4. per year
    rows = []
    for k in CLS:
        for v, ys in S["yearly"][k].items():
            for y, r in ys.items():
                lo, hi = ci(r["diff_ci"])
                rows.append({"class": CLS[k], "year": int(y), "months": "May-Sep", "variable": VAR[v][0], "unit": VAR[v][1],
                             "n_inside": r["n_in"], "n_outside": r["n_out"], "median_inside": r["median_in"],
                             "median_outside": r["median_out"], "median_diff_in_minus_out": r["diff"],
                             "diff_ci95_low": lo, "diff_ci95_high": hi})
    save("inside_outside_may_sep_by_year.csv", rows, ["sec35"], "May-Sep inside vs outside medians for each year, both "
         "classes (CI from only 5 months per year, so rough)", "Sec 3.5 draft comment; supplement violins")
    save("inside_outside_IF_by_month_year.csv",
         [{"class": "IF", "year": r["year"], "month": c.MONTH_NAMES[r["month"] - 1], "variable": VAR[v][0], "unit": VAR[v][1],
           "n_inside": r["n_in"], "n_outside": r["n_out"], "median_inside": r[v]["median_in"],
           "median_outside": r[v]["median_out"], "violin_median_inside": r[v]["violin_in"],
           "violin_median_outside": r[v]["violin_out"]} for r in S["month_years"] for v in ("a412", "s275", "s300")],
         ["sec35"], "IF medians for each of the 50 May-Sep months; violin_* = median bar as drawn (after the +-3 SD trim)",
         "Sec 3.5 draft comment (check of the values read off the violins)")

    # 5. Chl-binned
    bins, summ = [], []
    for key, w in (("binned", 0.2), ("binned_fine", 0.05)):
        for scope, vs in S[key].items():
            for v, d in vs.items():
                head = {"bin_width_log10": w, "months": scope, "variable": VAR[v][0], "unit": VAR[v][1]}
                for b in d["bins"]:
                    bins.append({**head, "log10_chl_low": b["lo"], "log10_chl_high": b["hi"], "n_inside": b["n_in"],
                                 "n_outside": b["n_out"], "median_inside": b["median_in"], "median_outside": b["median_out"],
                                 "median_diff_in_minus_out": b["diff"], "diff_ci95_low": b["diff_ci"][0],
                                 "diff_ci95_high": b["diff_ci"][1], "diff_pct": b["pct"], "diff_pct_ci95_low": b["pct_ci"][0],
                                 "diff_pct_ci95_high": b["pct_ci"][1]})
                s = d["summary"]
                summ.append({**head, "n_bins": s["n_bins"], "n_inside": s["n_in"], "weighted_diff_in_minus_out": s["diff"],
                             "diff_ci95_low": s["diff_ci"][0], "diff_ci95_high": s["diff_ci"][1], "weighted_diff_pct": s["pct"],
                             "diff_pct_ci95_low": s["pct_ci"][0], "diff_pct_ci95_high": s["pct_ci"][1],
                             "n_bins_ci_above_0": s["bins_ci_above_0"], "n_bins_ci_below_0": s["bins_ci_below_0"],
                             "n_bins_ci_includes_0": s["bins_ci_incl_0"]})
    save("chl_binned_medians.csv", bins, ["sec35"], "IF inside vs outside medians at the same Chl-a, one row per bin "
         "(0.2 and 0.05 wide bins, May-Sep and all months)", "Sec 3.5 draft comment; `outputs/redo/figs/chl_binned_medians.png`")
    save("chl_binned_summary.csv", summ, ["sec35"], "One weighted inside-minus-outside difference per variable "
         "(weights = inside count per bin)", "Sec 3.5 draft comment")

    # 6. correlations (the JSON labels carry older figure numbers)
    scopes = {"May 2018 (Fig 17)": ("May 2018", "Fig 17"), "May-Sep (Fig 19)": ("May-Sep 2010-2019", "Fig 18"),
              "Oct-Apr (Fig 20)": ("Oct-Apr 2010-2019", "Fig 19"), "all months (Fig 18)": ("All months 2010-2019", "Fig 20")}
    rows = []
    for k in CLS:
        for s, (lab, fig) in scopes.items():
            r = P["corr_a412_chl"][k][s]
            for stat, nm in (("pearson_log10", "Pearson (log10-log10)"), ("spearman", "Spearman")):
                d = r["diff_out_b"][stat]
                lo, hi = ci(d.get("ci95"))
                rows.append({"class": CLS[k], "scope": lab, "paper_figure": fig if k == "iforest" else "", "statistic": nm,
                             "n_inside": r["in"]["n"], "r_inside": r["in"][stat], "n_outside": r["out_b"]["n"],
                             "r_outside": r["out_b"][stat], "diff_in_minus_out": d["diff"], "diff_ci95_low": lo,
                             "diff_ci95_high": hi, "bootstrap_p": d.get("p_two_sided")})
    save("correlation_acdom412_chl.csv", rows, ["paper"], "aCDOM412 vs Chl-a correlations inside and outside, all scopes "
         "(no CI for a single month; bootstrap_p cannot go below 0.0005)", "Sec 3.5, Figs 17-20")

    # 7. fits
    rows = [{"scope": "All months 2010-2019", "paper_figure": "", "y": f"log10 {VAR[v][0]}", "group": g, "slope": f_["slope"],
             "intercept": f_["intercept"], "r2": f_["r2"], "n_pixel_days": f_["n"], "slope_ci95_low": None,
             "slope_ci95_high": None, "n_bootstrap_blocks": None, "source_script": "experiments/" + SCRIPT["pooled_fits"]}
            for v, gs in J["pooled_fits"].items() for g, f_ in gs.items()]
    rows += [{"scope": d["scope"], "paper_figure": "Fig " + k[3:], "y": "log10 aCDOM412", "group": g, "slope": d[g]["slope"],
              "intercept": d[g]["intercept"], "r2": d[g]["r2"], "n_pixel_days": d[g]["n"],
              "slope_ci95_low": d[g]["slope_ci95_block"][0], "slope_ci95_high": d[g]["slope_ci95_block"][1],
              "n_bootstrap_blocks": d[g]["blocks"], "source_script": "experiments/" + SCRIPT["fig_fits"]}
             for k, d in J["fig_fits"].items() for g in ("inside", "outside")]
    save("loglog_fits.csv", rows, ["pooled_fits", "fig_fits"], "OLS fits of log10 y on log10 Chl-a, IF class (slope, intercept, "
         "R^2; block-bootstrap slope CI for the Figs 17-20 rows)", "Figs 17-20; the two fit plots in the email")

    # 8. Table 2 etc.
    Z = P["if_zone_counts"]
    save("table2_IF_class_by_calendar_month.csv",
         [{"month": MN[m], "n_years_with_class": r["n_years_with_class"], "years_with_class": " ".join(map(str, r["years"])),
           "mean_area_pct_all_10_years": r["mean_pct_deep_all_years"],
           "mean_area_pct_years_with_class": r["mean_pct_deep_years_with_class"],
           "climatology_class_px": Z["climatology"][m], "climatology_class_pct": 100 * Z["climatology"][m] / DEEP}
          for m, r in Z["by_calendar_month"].items()], ["paper"],
         "Years with an IF class and mean area per calendar month; class size in the 2010-2019 climatology", "Table 2, Sec 3.3, Fig 10")
    save("IF_class_area_2018_by_depth_cutoff.csv",
         [{"month": MN[m], "depth_cutoff_m": d, "class_px": r[f"{d}m"], "all_water_deeper_than_cutoff_px": r["deep_px"][f"{d}m"],
           "class_pct_of_that_water": 100 * r[f"{d}m"] / r["deep_px"][f"{d}m"]}
          for m, r in P["depth_cutoff_2018"].items() for d in (5, 10, 20)], ["paper"],
         "2018 IF class area with a 5, 10 or 20 m depth cutoff", "Sec 2 (choice of the 10 m cutoff)")

    # 9. K-means, slope, IF feature importance
    prep = {"a0_raw_nodepth": "unscaled, no depth mask", "a_raw": "unscaled", "b_standard": "standardized", "c_yeojohnson": "Yeo-Johnson"}
    save("kmeans_centroid_separation.csv",
         [{"preprocessing": prep[v], "k": int(k), **{f"{n}_pct": r[n] for n in ("log10_chl", "sst", "ssl")}}
          for v, ks in P["kmeans_sq_sep_share_pct"].items() for k, r in ks.items()], ["paper"],
         "Share of squared K-means centroid separation per feature (first computed by `redo/kmeans_compare.py`)", "Sec 2, Table 1, Table S1")
    reg = {"climatology_class_union": "IF class in any month of the climatology", "any_month_year_class": "IF class in any of the 120 maps",
           "all_deep_pixels": "All pixels >= 10 m"}
    save("bathymetric_slope.csv", [{"region": t, "region_px": P["slope"][k]["n_px"], "max_deg": P["slope"][k]["max_deg"],
         "p95_deg": P["slope"][k]["p95_deg"], "median_deg": P["slope"][k]["median_deg"],
         "pct_of_pixels_below_1deg": P["slope"][k]["pct_below_1deg"]} for k, t in reg.items()], ["paper"],
         "Seafloor slope (GEBCO) inside the IF class", "Sec 2 (slope check)")
    save("IF_surrogate_feature_importance.csv",
         [{"year": r["year"], "month": c.MONTH_NAMES[r["month"] - 1], "sst_anomaly_importance": r["anom__sst_anom"],
           "ssl_anomaly_importance": r["anom__ssl_anom"]} for r in J["if_info"]["surrogate_importances"]], ["if_info"],
         "Random-forest surrogate: how much each input explains the IF score, per monthly map", "Not matched to a paper table")

    md = ["# Yucatan results", "", "The saved numbers behind the paper draft and the emails, one table per CSV. Generated by "
          "`experiments/redo/export_results.py` from saved outputs; rerun it after any analysis changes. Script paths are under "
          "`yucatan/experiments/`. Source run date = when the saved output that was read was last written.", "", "## Definitions", "",
          f"- **Pixels:** daily, 2010-2019, water at least 10 m deep ({DEEP:,} grid pixels). Shallower water is in neither group.",
          "- **IF class:** one map per month. Isolation-forest score at or above the month's 90th percentile, SST anomaly z < -0.5 and "
          "SSL anomaly z < 1.0. The percentile and z-scores use only pixels >= 10 m.",
          "- **-1 sigma class:** one map per month. Monthly mean SST below that month's spatial mean minus 1 SD, pixels >= 10 m.",
          "- **Inside / outside:** each daily pixel takes the class map of its own month. Outside = pixels >= 10 m not in the class. "
          "Differences are inside minus outside.",
          f"- **95% CI:** block bootstrap, B = {P['bootstrap_B']}. Blocks are month-years for pooled months, years for one calendar month, "
          "and days for the May 2018 fit.", "- **n_inside / n_outside:** pixel-days. They are not independent samples.",
          "- **Chl-a** is log10 of mg m^-3. Columns with no value are blank.", "", "## Files", "",
          "| File | What it is | Supports | Source script | Source run date | Rows |", "|---|---|---|---|---|---|"]
    md += [f"| [{n}]({n}) | {w} | {u} | {s} | {d} | {k} |" for n, w, u, s, d, k in index]
    (RES / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(f"{i[0]}  {i[-1]}" for i in index))


if __name__ == "__main__":
    main()
