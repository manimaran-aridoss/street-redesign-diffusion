# Results figures and tables for the street-redesign paper.
# Reads RES (folder with per_image_metrics.csv, summary_dataset_level.json,
# times.json, optional miou_edited_region.json / per_class_iou.json) and writes
# figures (PNG) and tables (CSV + LaTeX) to OUT.
import json, os, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ORDER = ["cn_orig", "v1_naive", "seg_ade", "dual", "local"]
NAME = {"real": "Real photographs", "cn_orig": "CN-Seg, orig. layout",
        "v1_naive": "Naive colour coding", "seg_ade": "Seg-only (ADE20K)",
        "dual": "Proposed, global", "local": "Proposed, scene-pres."}
SHORT = {"real": "Real", "cn_orig": "CN-Seg\n(orig.)", "v1_naive": "Naive\ncolours",
         "seg_ade": "Seg-only", "dual": "Proposed\nglobal", "local": "Proposed\nscene-pres."}
# fixed colour per method (rule 4.1); proposed methods saturated, others muted
COL = {"real": "#6B6B6B", "cn_orig": "#9AA5B1", "v1_naive": "#C9A27E",
       "seg_ade": "#8FB3C9", "dual": "#1F5FAD", "local": "#D1495B"}
MARK = {"real": "o", "cn_orig": "D", "v1_naive": "v", "seg_ade": "s", "dual": "^", "local": "o"}
INTV = {1: "Wider\nsidewalk", 2: "Street\ntrees", 3: "Cycle\nlane", 4: "Street\nlamps", 5: "Zebra\ncrossing"}
CITY = {"frankfurt": "Frankfurt", "lindau": "Lindau", "munster": "Münster"}
rng = np.random.default_rng(0)


def boot_ci(x, n=1000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def load(res):
    d = pd.read_csv(os.path.join(res, "per_image_metrics.csv"))
    d["city"] = d["id"].str.split("_").str[0].map(CITY)
    s = json.load(open(os.path.join(res, "summary_dataset_level.json")))
    t = json.load(open(os.path.join(res, "times.json")))
    extra = {}
    for f in ("miou_edited_region.json", "per_class_iou.json"):
        p = os.path.join(res, f)
        if os.path.exists(p):
            extra[f] = json.load(open(p))
    return d, s, t, extra


def tables(d, s, t, extra, out):
    n = d[d.method == "real"].shape[0]
    rows = []
    for m in ["real"] + ORDER:
        g = d[d.method == m]
        r = {"method": NAME[m], "FID": s[m].get("FID"), "KIDx1000": s[m].get("KIDx1000"),
             "mIoU": s[m].get("mIoU"),
             "mIoU_M": extra.get("miou_edited_region.json", {}).get(m)}
        for c in ["bf1", "clip", "lpips_u", "ssim_u", "psnr_u", "zebra_contrast"]:
            mu, lo, hi = boot_ci(g[c])
            r[c] = mu; r[c + "_lo"] = lo; r[c + "_hi"] = hi
        r["sec_per_img"] = np.mean(list(t[m].values())) if m in t else np.nan
        rows.append(r)
    main = pd.DataFrame(rows)
    main.to_csv(os.path.join(out, "table_main_full.csv"), index=False)

    # per-intervention table with CIs
    rows = []
    for m in ORDER[1:]:
        g = d[d.method == m]
        r = {"method": NAME[m]}
        for k in range(1, 6):
            for pre in ("IF", "IBR"):
                mu, lo, hi = boot_ci(100 * g[f"{pre}_{k}"])
                r[f"{pre}_{k}"] = mu; r[f"{pre}_{k}_lo"] = lo; r[f"{pre}_{k}_hi"] = hi
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "table_interventions_full.csv"), index=False)

    # per-city table (per-image mIoU mean and CI)
    rows = []
    for m in ["real"] + ORDER:
        r = {"method": NAME[m]}
        for c in CITY.values():
            g = d[(d.method == m) & (d.city == c)]
            mu, lo, hi = boot_ci(100 * g["miou_img"])
            r[c] = mu; r[c + "_lo"] = lo; r[c + "_hi"] = hi; r[c + "_n"] = len(g)
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "table_city.csv"), index=False)

    # paired significance tests (Wilcoxon signed-rank, Holm-corrected)
    pairs = [("v1_naive", "seg_ade", "label-space bridge"),
             ("seg_ade", "dual", "edge cue"),
             ("dual", "local", "scene preservation")]
    metrics = [("miou_img", "per-image mIoU", 1), ("bf1", "boundary F1", 1),
               ("zebra_contrast", "zebra contrast", 1), ("IBR_3", "IBR cycle lane", 1),
               ("IBR_5", "IBR zebra", 1), ("lpips_u", "LPIPS (unedited)", -1)]
    rows = []
    for a, b, what in pairs:
        A = d[d.method == a].set_index("id"); B = d[d.method == b].set_index("id")
        for c, cname, sign in metrics:
            x = pd.concat([A[c], B[c]], axis=1, keys=["a", "b"]).dropna()
            if len(x) < 5 or np.allclose(x.a, x.b):
                continue
            diff = x.b - x.a
            w = stats.wilcoxon(x.b, x.a)
            # matched-pairs rank-biserial correlation
            rk = stats.rankdata(np.abs(diff[diff != 0]))
            rpos = rk[(diff[diff != 0] > 0).values].sum(); rneg = rk[(diff[diff != 0] < 0).values].sum()
            rbc = (rpos - rneg) / (rpos + rneg)
            rows.append({"comparison": f"{NAME[a]} vs {NAME[b]}", "component": what,
                         "metric": cname, "n_pairs": len(x),
                         "median_diff": float(np.median(diff)),
                         "improved": bool(sign * np.median(diff) > 0),
                         "W": float(w.statistic), "p": float(w.pvalue), "r_rb": float(rbc)})
    sig = pd.DataFrame(rows)
    # Holm correction across all tests
    o = np.argsort(sig.p.values); m = len(o); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * sig.p.values[j])); adj[j] = run
    sig["p_holm"] = adj
    sig.to_csv(os.path.join(out, "table_significance.csv"), index=False)
    return main, sig, n


def style_ax(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def fig_overview(d, s, main, out, n):
    # Methods: fig_overview.png
    # 1. FID, KID and mIoU are dataset-level values from the notebook's summary file.
    # 2. Boundary F1 and LPIPS on the unedited region are per-image means.
    # 3. Error bars: 95% bootstrap confidence intervals (1,000 resamples over images).
    # 4. LPIPS uses a log axis because the scene-preserving variant is ~1000x lower.
    ms = ORDER
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6))
    x = np.arange(len(ms))
    panels = [("FID", "FID (lower = better)", axs[0, 0], None),
              ("KIDx1000", "KID × 10³ (lower = better)", axs[0, 1], None),
              ("mIoU", "mIoU, % (higher = better)", axs[1, 0], "real"),
              ("bf1", "Boundary F1 (higher = better)", axs[1, 1], "real")]
    for key, lab, ax, ref in panels:
        v = main.set_index("method").loc[[NAME[m] for m in ms], key].values.astype(float)
        bars = ax.bar(x, v, color=[COL[m] for m in ms], edgecolor="0.25", lw=0.5, width=0.7)
        if key + "_lo" in main:
            lo = main.set_index("method").loc[[NAME[m] for m in ms], key + "_lo"].values
            hi = main.set_index("method").loc[[NAME[m] for m in ms], key + "_hi"].values
            ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="0.15", lw=0.8, capsize=2)
        for xi, vi in zip(x, v):
            ax.text(xi, vi, f"{vi:.3g}" if key == "bf1" else f"{vi:.1f}", ha="center", va="bottom", fontsize=7)
        if ref:
            rv = main.set_index("method").loc[NAME[ref], key]
            ax.axhline(rv, color="0.35", ls="--", lw=0.8)
            ax.text(len(ms) - 0.45, rv, "real photos", ha="right", va="bottom", fontsize=7, color="0.35")
        ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in ms], fontsize=7)
        ax.set_ylabel(lab, fontsize=8); style_ax(ax); ax.margins(y=0.12)
    for ax, l in zip(axs.flat, "abcd"):
        ax.text(-0.14, 1.04, l, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_overview.png"), dpi=400); plt.close(fig)


def fig_interventions(d, out):
    # Methods: fig_interventions.png
    # 1. For every image and intervention, IF = share of its pixels the segmenter assigns
    #    to the expected class; IBR = share of its outline found as an image edge (2 px).
    # 2. Points are means over images; error bars are 95% bootstrap confidence intervals.
    ms = ORDER[1:]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=False)
    for ax, pre, lab in [(axs[0], "IF", "Intervention fidelity, %"), (axs[1], "IBR", "Boundary recall, %")]:
        for j, m in enumerate(ms):
            g = d[d.method == m]
            xs = np.arange(1, 6) + (j - 1.5) * 0.17
            st = [boot_ci(100 * g[f"{pre}_{k}"]) for k in range(1, 6)]
            mu = np.array([a for a, _, _ in st]); lo = np.array([b for _, b, _ in st]); hi = np.array([c for _, _, c in st])
            ax.errorbar(xs, mu, yerr=[mu - lo, hi - mu], fmt=MARK[m], color=COL[m], mec="0.2", mew=0.4,
                        ms=5, lw=0.9, capsize=1.5, label=NAME[m])
        ax.set_xticks(range(1, 6)); ax.set_xticklabels([INTV[k] for k in range(1, 6)], fontsize=7)
        ax.set_ylabel(lab + " (higher = better)", fontsize=8); ax.set_ylim(0, 100); style_ax(ax)
    axs[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(1.1, 1.22), ncol=4,
                  handletextpad=0.2, columnspacing=0.8)
    for ax, l in zip(axs, "ab"):
        ax.text(-0.14, 1.02, l, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "fig_interventions.png"), dpi=400); plt.close(fig)


def fig_distributions(d, out):
    # Methods: fig_distributions.png
    # 1. Per-image values of four metrics for every method (one point per image).
    # 2. Boxes: median and interquartile range; whiskers 1.5 IQR; points jittered.
    ms = ORDER
    mets = [("bf1", "Boundary F1"), ("zebra_contrast", "Zebra contrast (grey levels)"),
            ("ssim_u", "SSIM, unedited region"), ("clip", "CLIP score")]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6))
    for ax, (c, lab) in zip(axs.flat, mets):
        data = [d[d.method == m][c].dropna().values for m in ms]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color="0.1", lw=1.2))
        for p, m in zip(bp["boxes"], ms):
            p.set_facecolor(COL[m]); p.set_alpha(0.55); p.set_edgecolor("0.25")
        for i, v in enumerate(data):
            ax.scatter(i + 1 + rng.uniform(-0.16, 0.16, len(v)), v, s=4, color=COL[ms[i]], edgecolor="0.3", lw=0.2, zorder=3)
        if c == "zebra_contrast":
            ax.axhline(0, color="0.4", lw=0.7, ls=":")
        ax.set_xticks(range(1, len(ms) + 1)); ax.set_xticklabels([SHORT[m] for m in ms], fontsize=7)
        ax.set_ylabel(lab, fontsize=8); style_ax(ax)
    for ax, l in zip(axs.flat, "abcd"):
        ax.text(-0.14, 1.04, l, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_distributions.png"), dpi=400); plt.close(fig)


def fig_city_tradeoff(d, s, t, out):
    # Methods: fig_city_tradeoff.png
    # 1. (a) Per-image mIoU averaged by city; error bars 95% bootstrap CIs.
    # 2. (b) Mean wall-clock seconds per image (T4 GPU) against dataset-level FID.
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]; ms = ["real"] + ORDER; cities = list(CITY.values())
    w = 0.13
    for j, m in enumerate(ms):
        st = [boot_ci(100 * d[(d.method == m) & (d.city == c)]["miou_img"]) for c in cities]
        mu = np.array([a for a, _, _ in st]); lo = np.array([b for _, b, _ in st]); hi = np.array([c for _, _, c in st])
        xs = np.arange(3) + (j - 2.5) * w
        ok = ~np.isnan(mu)
        ax.bar(xs[ok], mu[ok], w, color=COL[m], edgecolor="0.25", lw=0.4, label=NAME[m])
        ax.errorbar(xs[ok], mu[ok], yerr=[(mu - lo)[ok], (hi - mu)[ok]], fmt="none", ecolor="0.15", lw=0.6, capsize=1)
    ns = [d[(d.method == "real") & (d.city == c)].shape[0] for c in cities]
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{c}\n(n={k})" for c, k in zip(cities, ns)], fontsize=7)
    ax.set_ylabel("Per-image mIoU, % (higher = better)", fontsize=8); style_ax(ax)
    ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.62, 1.30),
              handlelength=1, columnspacing=0.6)
    ax = axs[1]
    for m in ORDER:
        sec = np.mean(list(t[m].values())); f = s[m]["FID"]
        ax.scatter(sec, f, s=40, marker=MARK[m], color=COL[m], edgecolor="0.2", lw=0.5, zorder=3)
        ax.annotate(SHORT[m].replace("\n", " "), (sec, f), xytext=(5, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Seconds per image (T4 GPU)", fontsize=8); ax.set_ylabel("FID (lower = better)", fontsize=8)
    style_ax(ax); ax.margins(0.18)
    for a, l in zip(axs, "ab"):
        a.text(-0.16, 1.02, l, transform=a.transAxes, fontsize=10, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(out, "fig_city_tradeoff.png"), dpi=400); plt.close(fig)


def fig_per_class(extra, out):
    # Methods: fig_per_class.png
    # 1. Per-class IoU (%) of the Cityscapes segmenter on each method's outputs,
    #    from confusion matrices summed over all images (notebook cell 9b).
    pc = extra.get("per_class_iou.json")
    if not pc:
        return False
    ms = ["real"] + ORDER
    classes = pc["classes"]
    M = np.array([pc[m] for m in ms]) * 100
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "–" if np.isnan(M[i, j]) else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                    color="white" if M[i, j] < 55 else "black")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=50, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([NAME[m] for m in ms], fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("IoU, %", fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_per_class.png"), dpi=400); plt.close(fig)
    return True


def run(res, out):
    os.makedirs(out, exist_ok=True)
    d, s, t, extra = load(res)
    main, sig, n = tables(d, s, t, extra, out)
    fig_overview(d, s, main, out, n)
    fig_interventions(d, out)
    fig_distributions(d, out)
    fig_city_tradeoff(d, s, t, out)
    fig_per_class(extra, out)
    return main, sig, n
