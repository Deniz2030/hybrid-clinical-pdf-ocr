"""Statistics for the test reports.

  python historical_stats.py <per_doc.json> <out.json>
per_doc.json: {"methods": [...], "rows": [{"id", "method", "fields_exact", "cer", ...}]} (all methods on the same reports)

For each method and measure: mean, SD, median, 95% bootstrap CI (percentile, 10 000 resamples of reports).
Paired comparisons with the reference method (first in the list): Wilcoxon signed-rank (zero differences dropped,
Pratt not used), Holm correction over the comparisons of one measure. Friedman test over all methods.
Per-field success rates (fields x methods) for the heat map.
"""
import sys, json, numpy as np
from scipy import stats as S

MEASURES = ("fields_exact", "fields_lenient", "cer", "wer", "tok_p", "cells", "sec")


def boot_ci(x, n=10000, seed=1):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1); return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p):
    idx = np.argsort(p); out = np.empty(len(p)); prev = 0
    for k, i in enumerate(idx):
        v = min(1.0, (len(p) - k) * p[i]); prev = max(prev, v); out[i] = prev
    return out.tolist()


def analyse(rows, methods, ref=None):
    ref = ref or methods[0]; ids = sorted({r["id"] for r in rows})
    get = {(r["method"], r["id"]): r for r in rows}
    R = {"reference": ref, "n_reports": len(ids), "desc": {}, "paired": {}, "friedman": {}, "per_field": {}}
    for m in methods:
        R["desc"][m] = {}
        for k in MEASURES:
            v = [get[(m, i)].get(k) for i in ids if (m, i) in get]
            v = [x for x in v if x is not None]
            if len(v) == len(ids):
                lo, hi = boot_ci(v)
                R["desc"][m][k] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), median=float(np.median(v)),
                                       q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)), ci95=[lo, hi])
    for k in MEASURES:
        ms = [m for m in methods if k in R["desc"][m]]
        if len(ms) < 2: continue
        X = np.array([[get[(m, i)][k] for i in ids] for m in ms])
        if len(ms) >= 3 and np.ptp(X) > 0:
            try: st, p = S.friedmanchisquare(*X); R["friedman"][k] = dict(chi2=float(st), p=float(p), methods=ms)
            except ValueError: pass
        comps, ps = [], []
        for j, m in enumerate(ms):
            if m == ref or ref not in ms: continue
            d = X[j] - X[ms.index(ref)]
            if np.all(d == 0): p = 1.0; st = 0.0
            else:
                st, p = S.wilcoxon(X[j], X[ms.index(ref)], zero_method="wilcox")
            comps.append(dict(method=m, mean_diff=float(d.mean()), ci95=list(boot_ci(d)), W=float(st), p=float(p))); ps.append(p)
        for c, ph in zip(comps, holm(np.array(ps)) if ps else []): c["p_holm"] = ph
        R["paired"][k] = comps
    for m in methods:
        rs = [get[(m, i)] for i in ids if (m, i) in get and "exact" in get[(m, i)]]
        if rs: R["per_field"][m] = {f: float(np.mean([r["exact"][f] for r in rs])) for f in rs[0]["exact"]}
    return R


if __name__ == "__main__":
    D = json.load(open(sys.argv[1], encoding="utf-8"))
    R = analyse(D["rows"], D["methods"], D.get("reference"))
    json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
    for m, v in R["desc"].items():
        if "fields_exact" in v: print(f"{m:34s} exact {v['fields_exact']['mean']:.2f} [{v['fields_exact']['ci95'][0]:.2f}, {v['fields_exact']['ci95'][1]:.2f}]")
    for c in R["paired"].get("fields_exact", []): print("  vs ref", c["method"], round(c["mean_diff"], 2), "p_holm", round(c["p_holm"], 4))
