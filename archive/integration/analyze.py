"""Audit archived predictions and build fixed, proxy-free submission recipes.

Run from any directory with the project .venv/bin/python. No fitting is performed.
Only the supplied rescaled 3,728-row proxy file supplies evaluation targets.
"""
from pathlib import Path
import hashlib
import json
import re
import sys
import platform

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "Hickathon/work"
ASHOT = ROOT / "Hickathon Ashot Work"
OUT = Path(__file__).resolve().parent
SUB = WORK / "submissions/ashot_20261129"
TARGETS = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
MOMENTS = {"V": (.485, .081), "A": (.518, .079)}
Y_PATH = ROOT / "Hickathon Work/y_test_1pct_mock_rescaled.csv"
CODEX = ROOT / "Hickathon Work Codex/experiments/democracy_ssl_20261129/submissions"


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def z(x):
    x = np.asarray(x, dtype=np.float64)
    assert np.isfinite(x).all() and x.std(ddof=0) > 1e-12
    return (x - x.mean()) / x.std(ddof=0)


def calibrate(x, t):
    mu, sd = MOMENTS[t]
    return mu + sd * z(x)


def calibrate_optional(x, t):
    """Constant placeholder axes cannot have their variance restored."""
    return calibrate(x, t) if np.std(x) > 1e-12 else np.full(len(x), np.nan)


def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 2 * np.mean((y-y.mean())*(p-p.mean())) / (
        y.var(ddof=0) + p.var(ddof=0) + (y.mean()-p.mean())**2)


def prediction_frame(p, ids=None):
    d = pd.read_csv(p, dtype={"id": "int64"})
    assert d.id.is_unique and d.id.notna().all(), str(p)
    d = d.set_index("id")
    if ids is not None:
        assert len(d) == len(ids) and set(d.index) == set(ids), str(p)
        d = d.loc[ids]
    return d


def metrics(mat, y, name, scope):
    ans = []
    for j, t in enumerate("VA"):
        if not np.isfinite(mat[:, j]).all() or mat[:, j].std() < 1e-12:
            continue
        p = calibrate(mat[:, j], t) if scope == "mock_moment_matched" else mat[:, j]
        ans.append(dict(name=name, target=t, scope=scope, n=len(y),
                        ccc=ccc(y[:, j], p), mean=p.mean(), sd=p.std(ddof=0)))
    return ans


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SUB.mkdir(parents=True, exist_ok=True)
    template_path = ROOT / "Hickathon/Hi!ckathon-Challenge/y_test_zero.csv"
    template = pd.read_csv(template_path)
    assert list(template.columns) == ["id", *TARGETS.values()]
    assert len(template) == 372812 and template.id.is_unique
    ids = template.id.to_numpy()
    ydf = pd.read_csv(Y_PATH).set_index("id")
    assert len(ydf) == 3728 and ydf.index.is_unique and set(ydf.index) <= set(ids)
    midx = pd.Index(ids).get_indexer(ydf.index)
    y = ydf[list(TARGETS.values())].to_numpy(float)
    checks = {"template": str(template_path), "template_sha256": digest(template_path),
              "target": str(Y_PATH), "target_sha256": digest(Y_PATH),
              "target_moments": {t: dict(mean=y[:, j].mean(), sd=y[:, j].std(ddof=0)) for j, t in enumerate("VA")},
              "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    checks["target_copies"] = {str(p.relative_to(ROOT)): digest(p) for p in ROOT.rglob("y_test_1pct_mock_rescaled.csv")}
    print("Target moments:", checks["target_moments"], flush=True)

    # Resolve every leaderboard basename explicitly. Prefer the submitted archive.
    board = pd.read_csv(WORK / "submissions/leaderboard_scores.csv")
    sources, rows, distributions, resolution = {}, [], [], []
    for r in board.to_dict("records"):
        name = r["file"]
        matches = sorted(ROOT.rglob(name))
        priority = [WORK / "submissions" / name, WORK / "submissions/candidates" / name,
                    WORK / "out" / name, CODEX / name]
        path = next((p for p in priority if p.is_file()), matches[0] if matches else None)
        if path is None:
            raise FileNotFoundError(name)
        d = prediction_frame(path, ids)
        a = d[list(TARGETS.values())].to_numpy(float)
        assert np.isfinite(a).all()
        sources[name] = a
        normalized = np.column_stack([calibrate_optional(a[:, j], t) for j, t in enumerate("VA")])
        rows += metrics(a[midx], y, name, "mock_moment_matched")
        rows += metrics(normalized[midx], y, name, "full_test_moment_matched")
        info = dict(r, resolved_path=str(path), sha256=digest(path), rows=len(a), matches=len(matches))
        for j, t in enumerate("VA"):
            mu, sd = MOMENTS[t]
            info.update({f"mean_{t}": a[:, j].mean(), f"sd_{t}": a[:, j].std(ddof=0),
                         f"moment_agreement_{t}": 2*sd*a[:, j].std(ddof=0)/(sd**2+a[:, j].var()+(mu-a[:, j].mean())**2),
                         f"mock_ccc_{t}": ccc(y[:, j], calibrate_optional(a[midx, j], t)),
                         f"full_calibrated_mock_ccc_{t}": ccc(y[:, j], normalized[midx, j])})
        resolution.append(info)
        print("Leaderboard:", name, round(info["mock_ccc_V"], 5), round(info["mock_ccc_A"], 5), flush=True)
    pd.DataFrame(resolution).to_csv(OUT / "leaderboard_overview.csv", index=False)

    # Audit all frozen predictions rather than trusting the heterogeneous archived metrics.
    archives = []
    for path in sorted((ASHOT / "résultats").glob("*/predictions_frozen.csv")):
        d = prediction_frame(path)
        assert set(d.index) == set(ydf.index)
        d = d.loc[ydf.index]
        experiment = path.parent.name
        selected = [c for c in d if c.endswith("|raw")]
        assert selected, str(path)
        for col in selected:
            model, t, variant = col.rsplit("|", 2)
            pred = d[col].to_numpy(float)
            if not np.isfinite(pred).all() or pred.std() < 1e-12:
                continue
            pp = calibrate(pred, t)
            archives.append(dict(experiment=experiment, model=model, target=t,
                                 n=len(pp), ccc=ccc(y[:, "VA".index(t)], pp),
                                 raw_mean=pred.mean(), raw_sd=pred.std(),
                                 legacy_two_feature=("twofeature" in model.lower() or "historique" in model.lower() or "archive02" in model.lower()),
                                 source=str(path), prediction_column=col))
        print("Ashot archive:", experiment, len(selected), "signals", flush=True)
    archive = pd.DataFrame(archives)
    archive.to_csv(OUT / "ashot_all_models_ccc.csv", index=False)
    best = archive[~archive.legacy_two_feature].sort_values("ccc", ascending=False).groupby(["experiment", "target"], sort=True).head(1)
    best.sort_values(["experiment", "target"]).to_csv(OUT / "ashot_experiment_best.csv", index=False)

    # Retain notebook sources and outputs as a text audit without executing or altering them.
    notebooks, imports = [], []
    for path in sorted((ASHOT / "notebooks").glob("*.ipynb")):
        nb = json.loads(path.read_text())
        code = "\n\n".join("".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "code")
        md = "\n\n".join("".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "markdown")
        text_output = "\n".join("".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs", []))
        notebooks.append(f"FILE {path.name}\n{md}\nCODE\n{code}\nOUTPUT\n{text_output}")
        imports.append(dict(file=path.name, code_cells=sum(c["cell_type"] == "code" for c in nb["cells"]),
                            imports="; ".join(re.findall(r"^(?:from|import) .+$", code, re.M)),
                            sha256=digest(path)))
    (OUT / "notebook_audit.txt").write_text("\n\n".join(notebooks))
    pd.DataFrame(imports).to_csv(OUT / "notebook_inventory.csv", index=False)
    checks["missing_shared_modules"] = [n for n in ["schema.py", "research_next.py"] if not (ASHOT / "notebooks" / n).exists()]

    raw_path = ASHOT / "résultats/08_full_test/full_raw.csv"
    raw = prediction_frame(raw_path, ids)
    exp = raw[["experts_V", "experts_A"]].to_numpy(float)
    expz = np.column_stack([z(exp[:, j]) for j in range(2)])
    shaped = expz.copy()
    shaped[:, 1] = z(np.tanh(expz[:, 1]))
    trees_path = CODEX / "ensemble_direct_trees.csv"
    trees = prediction_frame(trees_path, ids)[list(TARGETS.values())].to_numpy(float)
    simplex = sources["ensemble_manual_oof_simplex.csv"]
    # Four recipes fixed before their evaluation. No label-based weight search.
    recipes = {
        "ashot_01_experts_identity": expz,
        "ashot_02_experts_tanh_A": shaped,
        "ashot_03_trees75_experts25": .75*np.column_stack([z(trees[:, j]) for j in range(2)])+.25*shaped,
        "ashot_04_simplex75_experts25": .75*np.column_stack([z(simplex[:, j]) for j in range(2)])+.25*shaped,
    }
    recipes_manifest = {
        "ashot_01_experts_identity": "Eight Gaussian-midrank experts V; seven uniform-midrank experts A. Identity output shape.",
        "ashot_02_experts_tanh_A": "Same V. A = tanh(z(experts_A)), followed by moment matching.",
        "ashot_03_trees75_experts25": "0.75*z(ensemble_direct_trees) + 0.25*z(Ashot experts), with tanh on experts A before fusion.",
        "ashot_04_simplex75_experts25": "0.75*z(ensemble_manual_oof_simplex) + 0.25*z(Ashot experts), with tanh on experts A before fusion.",
    }
    # Freeze full predictions first. Labels are only consumed by evaluation below.
    candidate_manifest = []
    for name, score in recipes.items():
        p = np.column_stack([calibrate(score[:, j], t) for j, t in enumerate("VA")])
        assert ((p >= 0) & (p <= 1)).all(), name
        d = pd.DataFrame({"id": ids, **{c: p[:, j] for j, c in enumerate(TARGETS.values())}})
        path = SUB / f"{name}.csv"
        d.to_csv(path, index=False, float_format="%.12f")
        reloaded = prediction_frame(path, ids)[list(TARGETS.values())].to_numpy(float)
        assert np.isfinite(reloaded).all() and reloaded.shape == (372812, 2)
        for j, t in enumerate("VA"):
            assert abs(reloaded[:, j].mean()-MOMENTS[t][0]) < 1e-10
            assert abs(reloaded[:, j].std(ddof=0)-MOMENTS[t][1]) < 1e-10
            distributions.append(dict(name=name, target=t, rows=len(p), mean=reloaded[:, j].mean(),
                                      sd=reloaded[:, j].std(ddof=0), min=reloaded[:, j].min(),
                                      max=reloaded[:, j].max(), missing=0, clipped=0))
        sources[name] = reloaded
        candidate_manifest.append(dict(name=name, path=str(path), sha256=digest(path), recipe=recipes_manifest[name]))
    (OUT / "candidate_manifest.json").write_text(json.dumps(candidate_manifest, indent=2))
    pd.DataFrame(distributions).to_csv(OUT / "submission_checks.csv", index=False)

    # Reproduce 08 candidate archives and its tanh ensemble for audit only (proxy-trained legacy component).
    for name in ["baseline_candidate", "experts_candidate", "ensemble_candidate"]:
        path = ASHOT / f"résultats/08_full_test/{name}.csv"
        sources[f"ashot08_{name}"] = prediction_frame(path, ids)[list(TARGETS.values())].to_numpy(float)
    legacy_ens = raw[["ensemble_V", "ensemble_A"]].to_numpy(float)
    legacy_ens[:, 1] = np.tanh(z(legacy_ens[:, 1]))
    sources["ashot08_legacy_ensemble_tanh_diagnostic"] = np.column_stack([calibrate(legacy_ens[:, j], t) for j, t in enumerate("VA")])
    sources["ensemble_direct_trees.csv"] = trees
    for name in list(recipes) + ["ashot08_baseline_candidate", "ashot08_experts_candidate", "ashot08_ensemble_candidate", "ashot08_legacy_ensemble_tanh_diagnostic", "ensemble_direct_trees.csv"]:
        a = sources[name]
        rows += metrics(a[midx], y, name, "mock_moment_matched")
        n = np.column_stack([calibrate(a[:, j], t) for j, t in enumerate("VA")])
        rows += metrics(n[midx], y, name, "full_test_moment_matched")
    all_metrics = pd.DataFrame(rows)
    all_metrics.to_csv(OUT / "evaluation_ccc.csv", index=False)
    cand_metrics = all_metrics[all_metrics.name.isin(recipes)]
    cand_metrics.to_csv(OUT / "candidate_ccc.csv", index=False)
    print(cand_metrics.pivot(index="name", columns=["scope", "target"], values="ccc").round(6).to_string(), flush=True)

    # Metadata source/groups from Ashot's frozen ID-specific audit.
    groups_path = ASHOT / "résultats/02_multiview/evaluation_groups.csv"
    groups = prediction_frame(groups_path).loc[ydf.index]
    print("Evaluation group columns:", list(groups.columns), flush=True)
    assert "text_group" in groups and "source" in groups
    gix = list(groups.groupby("text_group", sort=True).indices.values())
    checks["mock_text_groups"] = len(gix)
    checks["candidate_input_hashes"] = {str(p): digest(p) for p in [raw_path, trees_path, CODEX / "ensemble_manual_oof_simplex.csv"]}
    checks["ashot_input_inventory"] = [dict(path=str(p.relative_to(ASHOT)), bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(ASHOT.rglob("*")) if p.is_file()]

    # Fixed scores for grouped bootstrap. Reapply the primary estimator's
    # moment matching in every draw; no model or blend is refitted.
    compare_names = list(recipes) + ["ensemble_direct_trees.csv", "ensemble_manual_oof_simplex.csv", "pred_test_v3_manual_blend.csv", "two_feature_rescaled.csv"]
    points = np.stack([np.column_stack([calibrate(sources[n][midx, j], t) for j, t in enumerate("VA")]) for n in compare_names])
    rng = np.random.default_rng(20261129)
    draws = np.empty((1000, len(compare_names), 2))
    for b in range(len(draws)):
        ix = np.concatenate([gix[i] for i in rng.integers(0, len(gix), len(gix))])
        pp, yy = points[:, ix, :], y[ix]
        pp = np.array([.485, .518])+np.array([.081, .079])*(pp-pp.mean(1, keepdims=True))/pp.std(1, keepdims=True)
        pm, ym = pp.mean(1), yy.mean(0)
        cov = np.mean((pp-pm[:, None, :])*(yy-ym)[None, :, :], axis=1)
        draws[b] = 2*cov/(pp.var(1)+yy.var(0)+(pm-ym)**2)
    boot = []
    for i, n in enumerate(compare_names):
        for j, t in enumerate("VA"):
            lo, hi = np.quantile(draws[:, i, j], [.025, .975])
            boot.append(dict(name=n, target=t, ccc=ccc(y[:, j], points[i, :, j]), low=lo, high=hi))
    pd.DataFrame(boot).to_csv(OUT / "bootstrap_ccc.csv", index=False)
    deltas = []
    for a, b in [("ashot_02_experts_tanh_A", "ashot_01_experts_identity"),
                 ("ashot_03_trees75_experts25", "ensemble_direct_trees.csv"),
                 ("ashot_04_simplex75_experts25", "ensemble_manual_oof_simplex.csv")]:
        ia, ib = compare_names.index(a), compare_names.index(b)
        for j, t in enumerate("VA"):
            lo, hi = np.quantile(draws[:, ia, j]-draws[:, ib, j], [.025, .975])
            deltas.append(dict(candidate=a, reference=b, target=t,
                               delta=ccc(y[:, j], points[ia, :, j])-ccc(y[:, j], points[ib, :, j]), low=lo, high=hi))
    pd.DataFrame(deltas).to_csv(OUT / "paired_bootstrap_deltas.csv", index=False)
    subgroups = []
    for i, name in enumerate(compare_names):
        for src in sorted(groups.source.unique()):
            ix = (groups.source == src).to_numpy()
            for j, t in enumerate("VA"):
                subgroups.append(dict(name=name, source=src, target=t, n=int(ix.sum()),
                                      ccc=ccc(y[ix, j], points[i, ix, j])))
    pd.DataFrame(subgroups).to_csv(OUT / "source_ccc.csv", index=False)
    for j, t in enumerate("VA"):
        mm = np.stack([z(sources[n][:, j]) for n in compare_names])
        pd.DataFrame(mm @ mm.T/len(ids), index=compare_names, columns=compare_names).to_csv(OUT/f"prediction_correlation_{t}.csv")
    checks.update(rows=len(ids), mock_rows=len(y), candidate_count=len(recipes),
                  ashot_archived_signals=len(archive), notebook_count=len(imports),
                  evaluation="Lin CCC only; positive affine rescaling to prescribed moments before every primary evaluation",
                  candidate_fitting="none", blend_weights="fixed 0.75/0.25, no proxy optimization",
                  bootstrap="1000 normalized-text group resamples, seed 20261129, fixed scores, predictions moment-matched separately in every draw",
                  subgroups="Subset the globally mock-calibrated predictions; no per-source moment matching")
    (OUT / "audit.json").write_text(json.dumps(checks, indent=2))
    print("COMPLETE", OUT, SUB, flush=True)


if __name__ == "__main__":
    main()
