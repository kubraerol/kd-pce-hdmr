"""Run all experiments of Part B and write results to results/<dataset>/.

    python scripts/run_experiments.py                # both datasets
    python scripts/run_experiments.py --datasets magic --quick

Every student is distilled in two variants:
  * "data": the distillation set is the training inputs X_train, labelled by
    the teacher's logit (standard KD on the transfer set);
  * "aug":  X_train plus the same number of synthetic points drawn from the
    product of the empirical marginals (features resampled independently),
    also labelled by the teacher. The teacher is a free oracle, so we can ask
    it about regions where the real data has no support (cf. the synthetic
    transfer sets of Bucilua et al., KDD 2006). These points cover the
    product measure on which Sobol' indices are defined.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdpce._compat import ensure_openmp  # noqa: E402

ensure_openmp()

from scipy.stats import spearmanr  # noqa: E402

from kdpce import data as D  # noqa: E402
from kdpce.ebm import EBMStudent  # noqa: E402
from kdpce.evaluation import (agreement, fidelity, fidelity_by_confidence,  # noqa: E402
                              independent_resample, mc_sobol)
from kdpce.pce import SparsePCE  # noqa: E402
from kdpce.teacher import load_teacher, train_teacher  # noqa: E402

# (degree, max_order) grid for the PCE student; within each variant the
# configuration with the lowest LOO error on its distillation set is selected.
CONFIGS = {
    "magic": dict(
        pce_grid=[(p, 1) for p in range(1, 7)] + [(p, 2) for p in range(2, 7)] + [(p, 3) for p in range(3, 6)],
        n_interaction_vars=None, max_terms=400,
        ebm_grid=[0, 5, 10, 20, 45], ebm_final=10, top_k=3, mc_N=8192,
    ),
    "har": dict(
        pce_grid=[(p, 1) for p in range(1, 5)] + [(p, 2) for p in range(2, 4)],
        n_interaction_vars=20, max_terms=500,
        ebm_grid=[0, 5, 10, 20], ebm_final=10, top_k=10, mc_N=1024,
    ),
    "musk": dict(  # not used in the report (teacher at chance level with a grouped split)
        pce_grid=[(p, 1) for p in range(1, 5)] + [(p, 2) for p in range(2, 4)],
        n_interaction_vars=20, max_terms=500,
        ebm_grid=[0, 5, 10, 20], ebm_final=10, top_k=10, mc_N=2048,
    ),
}
QUICK = {
    "magic": dict(pce_grid=[(1, 1), (3, 1), (3, 2), (4, 3)], ebm_grid=[0, 10], mc_N=1024),
    "har": dict(pce_grid=[(1, 1), (3, 1), (2, 2)], ebm_grid=[0, 10], mc_N=256),
    "musk": dict(pce_grid=[(1, 1), (3, 1), (2, 2)], ebm_grid=[0, 10], mc_N=256),
}
VARIANTS = ["data", "aug"]


def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def top_correlations(X, names, n=8):
    C = spearmanr(X).statistic
    iu = np.triu_indices_from(C, k=1)
    order = np.argsort(-np.abs(C[iu]))[:n]
    return [[names[iu[0][o]], names[iu[1][o]], float(C[iu][o])] for o in order]


def run(name: str, seed: int, quick: bool):
    cfg = dict(CONFIGS[name])
    if quick:
        cfg.update(QUICK[name])
    out_dir = ROOT / "results" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    R: dict = {"config": cfg, "seed": seed}
    rng = np.random.default_rng(seed)

    # ---------------- data ----------------
    ds = D.load(name, seed=seed)
    R["dataset"] = ds.summary()
    R["feature_names"] = ds.feature_names
    R["top_correlations"] = top_correlations(ds.X_train, ds.feature_names)
    log(f"{name}: {R['dataset']}")

    # ---------------- teacher ----------------
    t0 = time.time()
    train_teacher(ds, ROOT / "models" / f"{name}_teacher.json", seed=seed)
    teacher = load_teacher(ROOT / "models" / f"{name}_teacher.json")  # frozen copy from disk
    t_tr, t_te = teacher.logit(ds.X_train), teacher.logit(ds.X_test)
    R["teacher"] = {"n_trees": int(teacher.booster.num_boosted_rounds()),
                    "train_time_s": time.time() - t0,
                    "test": fidelity(t_te, t_te, ds.y_test)}  # only acc / auc are meaningful
    log(f"teacher: {R['teacher']['n_trees']} trees, test acc={R['teacher']['test']['accuracy']:.4f}"
        f" auc={R['teacher']['test']['auc']:.4f}")

    # distillation sets
    X_syn = independent_resample(ds.X_train, rng=rng)
    distill = {"data": (ds.X_train, t_tr),
               "aug": (np.vstack([ds.X_train, X_syn]), np.r_[t_tr, teacher.logit(X_syn)])}
    # off-manifold probe set: test marginals, dependence broken
    X_off = independent_resample(ds.X_test, rng=rng)
    t_off = teacher.logit(X_off)

    # ---------------- student 1: sparse PCE-HDMR ----------------
    R["pce_grid"], R["pce_paths"], pce_final = {}, {}, {}
    for var in VARIANTS:
        Xd, td = distill[var]
        rows, paths, models = [], {}, {}
        for degree, order in cfg["pce_grid"]:
            t0 = time.time()
            m = SparsePCE(degree=degree, max_order=order, max_terms=cfg["max_terms"],
                          n_interaction_vars=cfg["n_interaction_vars"], random_state=seed).fit(Xd, td)
            fit_time = time.time() - t0
            path = []  # fidelity along the LAR path: interpretability vs fidelity
            for k in m.k_grid_:
                m.set_n_terms(k)
                path.append({"k": k, "loo": m.loo_,
                             **fidelity(t_te, m.predict(ds.X_test), ds.y_test),
                             "off_agreement": fidelity(t_off, m.predict(X_off))["agreement"]})
            m.set_n_terms(m.best_k_)
            f = fidelity(t_te, m.predict(ds.X_test), ds.y_test)
            f_off = fidelity(t_off, m.predict(X_off))
            rows.append({"degree": degree, "max_order": order, "n_candidates": len(m.candidates_),
                         "n_terms": m.n_terms, "interaction_order": m.interaction_order, "loo": m.loo_,
                         "fit_time_s": fit_time, **f, "off_agreement": f_off["agreement"],
                         "off_r2": f_off["r2"]})
            paths[f"p{degree}_r{order}"] = path
            models[(degree, order)] = m
            log(f"PCE[{var}] p={degree} r={order}: terms={m.n_terms}/{len(m.candidates_)} loo={m.loo_:.4f} "
                f"agree={f['agreement']:.4f} r2={f['r2']:.4f} off_agree={f_off['agreement']:.4f} "
                f"({fit_time:.1f}s)")
        best = min(rows, key=lambda r: r["loo"])
        pce_final[var] = models[(best["degree"], best["max_order"])]
        for mm in models.values():
            mm.drop_training_cache()
        R["pce_grid"][var], R["pce_paths"][var] = rows, paths
        log(f"selected PCE[{var}]: p={best['degree']} r={best['max_order']} ({best['n_terms']} terms)")
    R["pce_selected"] = {v: {"degree": m.degree, "max_order": m.max_order, "n_terms": m.n_terms}
                         for v, m in pce_final.items()}

    # ---------------- student 2: EBM (GA2M) ----------------
    R["ebm_grid"], ebm_final = {}, {}
    for var in VARIANTS:
        Xd, td = distill[var]
        grid = cfg["ebm_grid"] if var == "data" else [cfg["ebm_final"]]
        rows = []
        for inter in grid:
            t0 = time.time()
            e = EBMStudent(interactions=inter, random_state=seed).fit(Xd, td)
            fit_time = time.time() - t0
            f = fidelity(t_te, e.predict(ds.X_test), ds.y_test)
            f_off = fidelity(t_off, e.predict(X_off))
            rows.append({"interactions": inter, "n_terms": e.n_terms, "n_parameters": e.n_parameters,
                         "fit_time_s": fit_time, **f, "off_agreement": f_off["agreement"],
                         "off_r2": f_off["r2"]})
            if inter == cfg["ebm_final"]:
                ebm_final[var] = e
            log(f"EBM[{var}] inter={inter}: terms={e.n_terms} agree={f['agreement']:.4f} r2={f['r2']:.4f} "
                f"off_agree={f_off['agreement']:.4f} ({fit_time:.1f}s)")
        R["ebm_grid"][var] = rows

    # ---------------- final students: fidelity in detail ----------------
    students = {f"PCE-{v}": pce_final[v] for v in VARIANTS} | {f"EBM-{v}": ebm_final[v] for v in VARIANTS}
    R["final"] = {}
    for sname, s in students.items():
        s_te, s_off = s.predict(ds.X_test), s.predict(X_off)
        R["final"][sname] = {
            "n_terms": s.n_terms,
            "test": fidelity(t_te, s_te, ds.y_test),
            "off_manifold": fidelity(t_off, s_off),
            "by_confidence": fidelity_by_confidence(t_te, s_te),
        }
        np.save(out_dir / f"pred_{sname}_test.npy", s_te)
        np.save(out_dir / f"pred_{sname}_off.npy", s_off)
    np.save(out_dir / "teacher_test.npy", t_te)
    np.save(out_dir / "teacher_off.npy", t_off)
    np.save(out_dir / "y_test.npy", ds.y_test)

    # ---------------- explanations ----------------
    # All variance-based indices refer to the same input measure: the product
    # of the empirical test marginals (independent inputs).
    log("explanations ...")
    t0 = time.time()
    mc_teacher = mc_sobol(teacher.logit, ds.X_test, N=cfg["mc_N"], rng=seed)
    shap_vals = teacher.tree_shap(ds.X_test)
    shap_imp = np.abs(shap_vals).mean(axis=0)
    I = {"SHAP_mean_abs": shap_imp,
         "Teacher_first_MC": mc_teacher["first"], "Teacher_total_MC": mc_teacher["total"]}
    R["variance_check"] = {}
    for v in VARIANTS:
        p, e = pce_final[v], ebm_final[v]
        sob = p.sobol()
        mc_p = mc_sobol(p.predict, ds.X_test, N=min(cfg["mc_N"], 2048), rng=seed + 1)
        e_prod = e.variance_importance(X_off)
        e_data = e.variance_importance(ds.X_test)
        I |= {f"PCE-{v}_first": sob["first"], f"PCE-{v}_total": sob["total"],
              f"PCE-{v}_total_MC": mc_p["total"],
              f"PCE-{v}_second_top": sorted(([list(k), x] for k, x in sob["second"].items()),
                                             key=lambda kv: -kv[1])[:10],
              f"EBM-{v}_first": e_prod["first"], f"EBM-{v}_total": e_prod["total"],
              f"EBM-{v}_total_on_data": e_data["total"],
              f"EBM-{v}_pairs_top": sorted(([list(k), x] for k, x in e_prod["pairs"].items()),
                                            key=lambda kv: -kv[1])[:10]}
        R["variance_check"][f"PCE-{v}"] = {"sum_c2": sob["variance"],
                                           "var_on_test_data": float(np.var(p.predict(ds.X_test))),
                                           "var_on_product_measure": float(np.var(p.predict(X_off)))}
    R["variance_check"]["teacher"] = {"var_on_test_data": float(np.var(t_te)),
                                      "var_on_product_measure": float(np.var(t_off))}
    R["importance"] = I
    R["sum_first_order"] = {k: float(np.sum(I[f"{k}_first"])) for k in
                            ["PCE-data", "PCE-aug", "EBM-data", "EBM-aug"]} | {
                               "Teacher": float(np.sum(mc_teacher["first"]))}
    log(f"explanations done ({time.time() - t0:.1f}s)")

    imps = {"PCE-data": I["PCE-data_total"], "PCE-aug": I["PCE-aug_total"],
            "EBM-data": I["EBM-data_total"], "EBM-aug": I["EBM-aug_total"],
            "Teacher Sobol (MC)": I["Teacher_total_MC"], "Teacher SHAP": shap_imp}
    R["agreement"] = agreement(imps, k=cfg["top_k"])

    # main effects of the most important features (for plots)
    top = np.argsort(-shap_imp)[:3]
    R["main_effects"] = {}
    for j in top:
        M = {"shap_x": ds.X_test[:, j], "shap_v": shap_vals[:, j]}
        for v in VARIANTS:
            M[f"PCE-{v}_x"], M[f"PCE-{v}_f"] = pce_final[v].main_effect(int(j), ds.X_train)
            M[f"EBM-{v}_x"], M[f"EBM-{v}_f"] = ebm_final[v].main_effect(int(j), ds.X_train)
        R["main_effects"][ds.feature_names[j]] = M

    with open(out_dir / "results.json", "w") as fh:
        json.dump(to_json(R), fh, indent=1)
    log(f"wrote {out_dir / 'results.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["magic", "har"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="small grids, for a smoke test")
    a = ap.parse_args()
    for name in a.datasets:
        run(name, a.seed, a.quick)


if __name__ == "__main__":
    main()
