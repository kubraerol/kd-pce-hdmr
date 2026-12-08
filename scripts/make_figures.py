"""Create the figures and LaTeX tables of the report from results/*/results.json.

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
COL = {"PCE-data": "#2a6fdb", "PCE-aug": "#0b2e6b", "EBM-data": "#f0a030", "EBM-aug": "#a14f00",
       "Teacher Sobol (MC)": "#2e9e5b", "Teacher SHAP": "#7a7a7a"}
SHORT = {"magic": "MAGIC", "har": "HAR", "musk": "Musk"}
TITLE = {"magic": "MAGIC ($d=10$)", "har": "HAR stand/sit ($d=561$)", "musk": "Musk v2 ($d=166$)"}
STUDENTS = ["PCE-data", "PCE-aug", "EBM-data", "EBM-aug"]


def load(name):
    p = ROOT / "results" / name / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def _best_path(R, var, order=None):
    rows = [x for x in R["pce_grid"][var] if order is None or x["max_order"] == order]
    if not rows:
        return None, None
    b = min(rows, key=lambda x: x["loo"])
    return b, R["pce_paths"][var][f"p{b['degree']}_r{b['max_order']}"]


IMP_KEYS = {"PCE-data": "PCE-data_total", "PCE-aug": "PCE-aug_total", "EBM-data": "EBM-data_total",
            "EBM-aug": "EBM-aug_total", "Teacher Sobol (MC)": "Teacher_total_MC", "Teacher SHAP": "SHAP_mean_abs"}
K_UNION = 10


def rho_topk(a, b, k=K_UNION):
    """Spearman correlation restricted to the union of the top-k features of a and b.

    With hundreds of features most importances are ~0 and their order is noise;
    restricting to features that at least one method deems important keeps the
    comparison meaningful. For d <= k this is the ordinary Spearman correlation."""
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.union1d(np.argsort(-a)[:k], np.argsort(-b)[:k])
    return float(spearmanr(a[idx], b[idx]).statistic)


def jaccard_topk(a, b, k):
    A, B = set(np.argsort(-np.asarray(a))[:k]), set(np.argsort(-np.asarray(b))[:k])
    return len(A & B) / len(A | B)


def agreement_matrix(R, metric="rho"):
    I = R["importance"]
    labs = list(IMP_KEYS)
    k = 3 if len(R["feature_names"]) <= 10 else 10
    f = (lambda a, b: rho_topk(a, b)) if metric == "rho" else (lambda a, b: jaccard_topk(a, b, k))
    return labs, np.array([[f(I[IMP_KEYS[x]], I[IMP_KEYS[y]]) for y in labs] for x in labs]), k


# ---------------------------------------------------------------------------
def fig_tradeoff(res):
    """Fidelity vs. number of terms, on data (top) and off-manifold (bottom)."""
    fig, axes = plt.subplots(2, len(res), figsize=(3.4 * len(res), 4.4), squeeze=False)
    for c, (name, R) in enumerate(res.items()):
        for r, (metric, ylab) in enumerate([("agreement", "agreement on test data"),
                                            ("off_agreement", "agreement on mixed points")]):
            ax = axes[r, c]
            orders = sorted({x["max_order"] for x in R["pce_grid"]["data"]})
            for order, ls in zip(orders, ["-", "--", ":"]):
                b, path = _best_path(R, "data", order)
                ax.plot([q["k"] for q in path], [q[metric] for q in path], ls, color=COL["PCE-data"], lw=1.1,
                        label=f"PCE-data, order$\\leq${order} ($p$={b['degree']})")
                ax.plot(b["n_terms"], b[metric], "o", color=COL["PCE-data"], ms=3)
            b, path = _best_path(R, "aug")
            ax.plot([q["k"] for q in path], [q[metric] for q in path], "-", color=COL["PCE-aug"], lw=1.6,
                    label=f"PCE-aug ($p$={b['degree']}, order$\\leq${b['max_order']})")
            ax.plot(b["n_terms"], b[metric], "o", color=COL["PCE-aug"], ms=3)
            eb = R["ebm_grid"]["data"]
            ax.plot([x["n_terms"] for x in eb], [x[metric] for x in eb], "s-", color=COL["EBM-data"], ms=3,
                    lw=1.1, label="EBM-data (0..k pairs)")
            for x in R["ebm_grid"]["aug"]:
                ax.plot(x["n_terms"], x[metric], "D", color=COL["EBM-aug"], ms=4, label="EBM-aug")
            ax.set_xscale("log")
            ax.set_xlabel("number of terms (log scale)")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title(TITLE[name])
        axes[0, c].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "tradeoff.pdf")
    plt.close(fig)


def _norm(v):
    v = np.clip(np.asarray(v, float), 0, None)
    return v / v.sum() if v.sum() > 0 else v


def fig_importance(res, n_show=10):
    fig, axes = plt.subplots(1, len(res), figsize=(3.4 * len(res), 3.0), squeeze=False)
    for c, (name, R) in enumerate(res.items()):
        I, names = R["importance"], R["feature_names"]
        series = {"PCE-data $S_T$": (I["PCE-data_total"], COL["PCE-data"]),
                  "PCE-aug $S_T$": (I["PCE-aug_total"], COL["PCE-aug"]),
                  "EBM-aug var. share": (I["EBM-aug_total"], COL["EBM-aug"]),
                  "Teacher $S_T$ (MC)": (I["Teacher_total_MC"], COL["Teacher Sobol (MC)"]),
                  "Teacher mean$|$SHAP$|$": (I["SHAP_mean_abs"], COL["Teacher SHAP"])}
        ref = _norm(I["Teacher_total_MC"])
        cand = set(np.argsort(-ref)[:n_show]) | set(np.argsort(-_norm(I["PCE-data_total"]))[:3])
        order = sorted(cand, key=lambda j: -ref[j])[: n_show + 2]
        ax = axes[0, c]
        w = 0.84 / len(series)
        for s, (lab, (v, col)) in enumerate(series.items()):
            ax.barh(np.arange(len(order)) + s * w, _norm(v)[order], height=w, color=col, label=lab)
        ax.set_yticks(np.arange(len(order)) + 0.42 - w / 2)
        ax.set_yticklabels([names[j] for j in order])
        ax.invert_yaxis()
        ax.set_xlabel("normalised importance")
        ax.set_title(TITLE[name])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "importance.pdf")
    plt.close(fig)


def fig_agreement(res):
    fig, axes = plt.subplots(1, len(res), figsize=(3.3 * len(res), 2.9), squeeze=False)
    for c, (name, R) in enumerate(res.items()):
        labs, M, _ = agreement_matrix(R, "rho")
        ax = axes[0, c]
        im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu")
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=40, ha="right")
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels(labs if c == 0 else [])
        for i in range(len(labs)):
            for j in range(len(labs)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > 0.6 else "black")
        ax.set_title(f"{TITLE[name]}: $\\rho_{{{K_UNION}}}$")
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    fig.savefig(FIG / "agreement.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_main_effects(res):
    items = [(name, feat, M) for name, R in res.items() for feat, M in R["main_effects"].items()]
    fig, axes = plt.subplots(1, len(items), figsize=(2.0 * len(items), 2.0), squeeze=False)
    for k, (name, feat, M) in enumerate(items):
        ax = axes[0, k]
        sx, sv = np.asarray(M["shap_x"]), np.asarray(M["shap_v"])
        ax.scatter(sx, sv - sv.mean(), s=0.6, alpha=0.15, color=COL["Teacher SHAP"], label="SHAP (teacher)",
                   rasterized=True)
        for s, ls in [("PCE-data", "-"), ("PCE-aug", "-"), ("EBM-data", "-")]:
            f = np.asarray(M[f"{s}_f"])
            ax.plot(M[f"{s}_x"], f - (f.mean() if s.startswith("EBM") else 0), ls, color=COL[s], lw=1.1,
                    label=s, drawstyle="steps-post" if s.startswith("EBM") else "default")
        lo, hi = np.quantile(sx, [0.005, 0.995])
        ax.set_xlim(lo, hi)
        ylo, yhi = np.quantile(sv - sv.mean(), [0.002, 0.998])
        pad = 0.4 * (yhi - ylo)
        ax.set_ylim(ylo - pad, yhi + pad)
        ax.set_title(f"{SHORT[name]}: {feat}", fontsize=7)
        if k == 0:
            ax.set_ylabel("effect on teacher logit")
            ax.legend(markerscale=6, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "main_effects.pdf")
    plt.close(fig)


def fig_failures(res):
    fig, axes = plt.subplots(len(res), 3, figsize=(6.8, 2.15 * len(res)), squeeze=False)
    for row, (name, R) in enumerate(res.items()):
        d = ROOT / "results" / name
        for col, (split, lab) in enumerate([("test", "test data"), ("off", "mixed points")]):
            t = np.load(d / f"teacher_{split}.npy")
            ax = axes[row, col]
            lim = np.quantile(np.abs(t), 0.995) * 1.15
            for s in ["PCE-data", "PCE-aug"]:
                p = np.load(d / f"pred_{s}_{split}.npy")
                ax.scatter(t, p, s=0.6, alpha=0.3, color=COL[s], label=s, rasterized=True)
                out = np.mean(np.abs(p) > 2 * lim)
                if out > 0.01:
                    ax.text(0.97, 0.04 + 0.1 * (s == "PCE-aug"), f"{s}: {100 * out:.0f}% off scale",
                            transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=COL[s])
            ax.plot([-lim, lim], [-lim, lim], "k", lw=0.6)
            ax.axhline(0, color="k", lw=0.3)
            ax.axvline(0, color="k", lw=0.3)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-2 * lim, 2 * lim)
            ax.set_xlabel("teacher logit")
            ax.set_ylabel("student logit")
            ax.set_title(f"{SHORT[name]}: {lab}")
            ax.legend(markerscale=6, loc="upper left")
        ax = axes[row, 2]
        w = 0.8 / len(STUDENTS)
        for i, s in enumerate(STUDENTS):
            rows = R["final"][s]["by_confidence"]
            ax.bar(np.arange(len(rows)) + (i - 1.5) * w, [r["agreement"] for r in rows], width=w,
                   color=COL[s], label=s)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([f"[{r['lo']:.0f},{r['hi']:.0f})".replace("inf)", "$\\infty$)") for r in rows])
        ax.set_xlabel("teacher $|$logit$|$ (confidence)")
        ax.set_ylabel("agreement (test)")
        ax.set_ylim(0.5, 1.0)
        ax.set_title(f"{SHORT[name]}: by confidence")
        ax.legend(loc="lower right", fontsize=5.5)
    fig.tight_layout()
    fig.savefig(FIG / "failures.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
def shared_topk(a, b, k):
    """Number of features that two importance vectors share among their top-k."""
    return len(set(np.argsort(-np.asarray(a))[:k]) & set(np.argsort(-np.asarray(b))[:k]))


def tables(res):
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{test data} & mixed points & \multicolumn{2}{c}{true labels} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(lr){7-8}",
         r"Data & Model & \#terms & Agr. & $R^2$ & Agr. & Acc. & AUC \\", r"\midrule"]
    for name, R in res.items():
        T = R["teacher"]["test"]
        L.append(f"{SHORT[name]} & Teacher (XGBoost, {R['teacher']['n_trees']} trees) & -- & -- & -- & -- & "
                 f"{T['accuracy']:.3f} & {T['auc']:.3f} \\\\")
        for s in STUDENTS:
            F = R["final"][s]
            L.append(f" & {s} & {F['n_terms']} & {F['test']['agreement']:.3f} & {F['test']['r2']:.3f} & "
                     f"{F['off_manifold']['agreement']:.3f} & {F['test']['accuracy']:.3f} & "
                     f"{F['test']['auc']:.3f} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (TAB / "fidelity.tex").write_text("\n".join(L))

    # explanation agreement: how many of the top-k features two explanations share
    other = {"PCE-data": "EBM-data", "EBM-data": "PCE-data", "PCE-aug": "EBM-aug", "EBM-aug": "PCE-aug"}
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r"Data & Explanation & vs.\ teacher Sobol' (MC) & vs.\ teacher SHAP & vs.\ other student \\",
         r"\midrule"]
    for name, R in res.items():
        I = R["importance"]
        k = 3 if len(R["feature_names"]) <= 10 else 10
        first = True
        for s in STUDENTS + ["Teacher SHAP"]:
            a = I[IMP_KEYS[s]]
            c1 = f"{shared_topk(a, I[IMP_KEYS['Teacher Sobol (MC)']], k)}/{k}"
            c2 = "--" if s == "Teacher SHAP" else f"{shared_topk(a, I[IMP_KEYS['Teacher SHAP']], k)}/{k}"
            c3 = f"{shared_topk(a, I[IMP_KEYS[other[s]]], k)}/{k} ({other[s]})" if s in other else "--"
            lab = f"{SHORT[name]} (top-{k})" if first else ""
            first = False
            L.append(f"{lab} & {s} & {c1} & {c2} & {c3} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (TAB / "agreement.tex").write_text("\n".join(L))

    # PCE grid (appendix-style) for both variants
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Data & Variant & $p$ & order & \#terms & LOO & Agr.\ (test) & Agr.\ (off) \\", r"\midrule"]
    for name, R in res.items():
        for var in ["data", "aug"]:
            for x in R["pce_grid"][var]:
                L.append(f"{name} & {var} & {x['degree']} & {x['max_order']} & {x['n_terms']} & {x['loo']:.3f} & "
                         f"{x['agreement']:.3f} & {x['off_agreement']:.3f} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (TAB / "pce_grid.tex").write_text("\n".join(L))


def main():
    res = {n: R for n in ["magic", "har"] if (R := load(n)) is not None}
    if not res:
        sys.exit("no results found; run scripts/run_experiments.py first")
    fig_tradeoff(res)
    fig_importance(res)
    fig_agreement(res)
    fig_main_effects(res)
    fig_failures(res)
    tables(res)
    print("figures ->", FIG, "\ntables  ->", TAB)


if __name__ == "__main__":
    main()
