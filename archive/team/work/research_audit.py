"""Read-only source audit and fixed label-free experiments.

proxy columns are read only by the reporting function, after predictions exist.
No submission or existing artifact is modified. Outputs go to work/out/research_audit/.
Run with a Python environment containing numpy, pandas, scipy, sklearn and pyarrow.
"""
from pathlib import Path
import hashlib
import json
import pickle
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtri
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from composites import VAL_SIGNS, ARO_SIGNS

OUT = HERE / "out" / "research_audit"
DATA = HERE.parent / "Hi!ckathon-Challenge"
SEED = 20261128


def text_hash(text):
    return hashlib.blake2b(" ".join(str(text).casefold().split()).encode(), digest_size=12).digest()


def ccc(pred, y):
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    den = pred.var() + y.var() + (pred.mean() - y.mean()) ** 2
    return float(2 * np.mean((pred - pred.mean()) * (y - y.mean())) / den) if den else np.nan


def normal_score(ref, values):
    ref = np.asarray(ref, float)
    ref = np.sort(ref[np.isfinite(ref)])
    x = np.asarray(values, float)
    x = np.where(np.isfinite(x), x, np.median(ref))
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return ndtri(np.clip((lo + hi) / (2 * len(ref)), 0.0001, 0.9999))


def e2_scores(frame, ref):
    def comp(df, signs):
        z = np.array([s * normal_score(ref[c], df[c]) for c, s in signs.items()])
        return z.mean(axis=0)
    rv = np.where(ref.r_proc_short > 0, 0, comp(ref, VAL_SIGNS))
    ra = comp(ref, ARO_SIGNS)
    v = np.where(frame.r_proc_short > 0, 0, comp(frame, VAL_SIGNS))
    a = comp(frame, ARO_SIGNS)
    ev = np.mean([normal_score(rv, v),
                  normal_score(ref.w2v_V, frame.w2v_V),
                  normal_score(ref.stu_V, frame.stu_V)], axis=0)
    ea = np.mean([normal_score(ra, a),
                  normal_score(ref.stu_A, frame.stu_A),
                  normal_score(ref.s6_excl, frame.s6_excl)], axis=0)
    ev = np.where(frame.r_proc_short > 0, 0, ev)
    ea_ref = np.mean([normal_score(ra, ra), normal_score(ref.stu_A, ref.stu_A),
                      normal_score(ref.s6_excl, ref.s6_excl)], axis=0)
    ea = np.where((frame.r_proc_short > 0) | (frame.r_verdict > 0),
                  np.quantile(ea_ref, 0.1), ea)
    return np.column_stack([ev, ea])


def family_scores(frame, ref, axis):
    signs = VAL_SIGNS if axis == "V" else ARO_SIGNS
    families = {}
    for col, sign in signs.items():
        group = ("native_lexicon" if col.startswith("lx_") else
                 "nrc" if col.startswith(("nrc_", "ctx_")) else
                 "procedure" if col.startswith("r_proc") or col == "r_verdict" else
                 "punctuation" if "excl" in col else "framing")
        families.setdefault(group, []).append(sign * normal_score(ref[col], frame[col]))
    return pd.DataFrame({g: np.mean(z, axis=0) for g, z in families.items()})


def load_selected_svd(ids):
    parts = []
    for filename in ("svd_word.parquet", "svd_char.parquet"):
        selected = []
        for batch in pq.ParquetFile(HERE / "cache" / "tfidf_svd" / filename).iter_batches(batch_size=50000):
            d = batch.to_pandas()
            selected.append(d[d.id.isin(ids)])
        parts.append(pd.concat(selected, ignore_index=True).set_index("id"))
    return pd.concat(parts, axis=1)


def build_mock_features():
    """Compute predictor features without loading the mock's proxy target columns."""
    from lexfeat import LexScorer, rule_features
    from score_induced import feats as induced_features
    wanted = set(pd.read_csv(HERE / "validation" / "y_test_1pct_mock.csv", usecols=["id"]).id)
    parts = []
    for chunk in pd.read_csv(DATA / "x_test_final.csv", chunksize=40000):
        parts.append(chunk[chunk.id.isin(wanted)])
    df = pd.concat(parts, ignore_index=True)
    assert len(df) == len(wanted) and df.id.is_unique
    df.clean_text = df.clean_text.fillna("")
    scorer = LexScorer(pickle.load(open(HERE / "cache" / "word_freq.pkl", "rb")))
    lex = scorer.frame(df)
    rule = rule_features(df)
    induced = pd.DataFrame([induced_features(t, s) for t, s in zip(df.clean_text, df.source)],
                           columns=["w2v_V", "w2v_A", "w2v_absV"])
    hv, tfidf = joblib.load(HERE / "cache" / "tfidf.joblib")
    x = tfidf.transform(hv.transform(("__src_" + df.source + " " + df.clean_text).values))
    students = pd.DataFrame({
        "stu_V": joblib.load(HERE / "cache" / "student_V.joblib").predict(x),
        "stu_A": joblib.load(HERE / "cache" / "student_A.joblib").predict(x),
        "s6_excl": joblib.load(HERE / "cache" / "student_excl.joblib").predict_proba(x)[:, 1],
    })
    return pd.concat([df, lex, rule, induced, students], axis=1)


def report(frame, predictions, partition):
    # Only this function accesses the proxy targets. Oracle columns are diagnostics,
    # not parameters or predictions that can be used for a submission.
    rows = []
    for name, p in predictions.items():
        for j, axis in enumerate(("V", "A")):
            y = frame[f"{axis}_proxy"].to_numpy()
            x = p[:, j]
            for source in ["all", *sorted(frame.source.unique())]:
                mask = np.ones(len(frame), bool) if source == "all" else frame.source.eq(source).to_numpy()
                xx, yy = x[mask], y[mask]
                if xx.std() < 1e-10:
                    continue
                # Affine moment matching uses eval labels solely to describe
                # scale sensitivity; it is an oracle diagnostic, not held-out CCC.
                oracle = yy.mean() + yy.std() * (xx - xx.mean()) / xx.std()
                rows.append(dict(partition=partition, method=name, axis=axis, source=source, n=len(xx),
                                 pearson=float(np.corrcoef(xx, yy)[0, 1]),
                                 spearman=float(pd.Series(xx).corr(pd.Series(yy), method="spearman")),
                                 ccc_oracle_affine_clipped=ccc(np.clip(oracle, 0, 1), yy)))
    return rows


def clustered_delta(frame, predictions):
    """Paired text-cluster bootstrap of a prespecified blend vs its baseline."""
    groups = pd.factorize(frame.clean_text.map(text_hash))[0]
    n_groups = groups.max() + 1
    rng = np.random.default_rng(SEED)
    result = {}
    for j, axis in enumerate(("V", "A")):
        y = frame[f"{axis}_proxy"].to_numpy()
        x = predictions["existing_E2_frozen_reference"][:, j]
        z = predictions["E2_plus_knn_equal_rank"][:, j]
        deltas = []
        for _ in range(500):
            w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[groups]
            def corr(a):
                am, ym = np.average(a, weights=w), np.average(y, weights=w)
                return np.average((a-am)*(y-ym), weights=w)/np.sqrt(
                    np.average((a-am)**2, weights=w)*np.average((y-ym)**2, weights=w))
            deltas.append(corr(z)-corr(x))
        result[axis] = dict(pearson_delta=float(np.corrcoef(z,y)[0,1]-np.corrcoef(x,y)[0,1]),
                            cluster_bootstrap_95pct=np.quantile(deltas, [.025,.975]).tolist())
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    t0 = time.time()
    full_ref = pd.read_parquet(HERE / "validation" / "val10k_feats.parquet")
    full_eval = pd.read_parquet(HERE / "validation" / "val5k_feats.parquet")
    label_cols = [c for c in full_ref if c.endswith(("_proxy", "_prior", "_conf"))]
    ref = full_ref.drop(columns=label_cols)
    ev5 = full_eval.drop(columns=[c for c in full_eval if c.endswith(("_proxy", "_prior", "_conf"))])
    mock_features = build_mock_features()
    ev = pd.concat([ev5, mock_features], ignore_index=True)
    # This reference set supplies only feature distributions, never target labels.
    preds = {"existing_E2_frozen_reference": e2_scores(ev, ref)}
    balanced, factor = [], []
    for axis in ("V", "A"):
        zref = family_scores(ref, ref, axis)
        zeval = family_scores(ev, ref, axis)
        balanced.append(zeval.mean(axis=1).to_numpy())
        fa = FactorAnalysis(n_components=1, random_state=SEED).fit(zref)
        sign = 1 if fa.components_.sum() >= 0 else -1
        factor.append(sign * fa.transform(zeval).ravel())
    b = np.column_stack(balanced)
    b[:, 0] = np.where(ev.r_proc_short > 0, 0, b[:, 0])
    preds["family_balanced_composite"] = b
    preds["one_factor_per_axis"] = np.column_stack(factor)
    preds["provided_NRC_means"] = ev[["nrc_V_mean", "nrc_A_mean"]].to_numpy()

    # Audit all texts with bounded memory; do not load the large numeric table.
    mock_raw = pd.read_parquet(HERE / "validation" / "y_test_1pct_proxy_mock_raw.parquet",
                               columns=["id", "source", "clean_text"])
    excluded_hashes = {text_hash(t) for t in pd.concat([ref.clean_text, ev.clean_text, mock_raw.clean_text])}
    train_features = pd.read_parquet(HERE / "cache" / "train_feats.parquet")
    sample_ids = set(train_features.sample(n=60000, random_state=SEED).id)
    kept_ids, train_counts = [], Counter()
    source_counts, duplicate_counts = {}, {}
    test_seen_train = Counter()
    for split, file in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        counts, seen = Counter(), Counter()
        for chunk in pd.read_csv(DATA / file, usecols=["id", "source", "clean_text"], chunksize=50000):
            chunk.clean_text = chunk.clean_text.fillna("")
            counts.update(chunk.source)
            hashes = chunk.clean_text.map(text_hash)
            seen.update(hashes)
            if split == "train":
                selected = chunk.id.isin(sample_ids) & ~hashes.isin(excluded_hashes)
                kept_ids.extend(chunk.loc[selected, "id"].tolist())
            else:
                for h, s in zip(hashes, chunk.source):
                    test_seen_train[s] += int(h in train_counts)
        source_counts[split] = dict(counts)
        duplicate_counts[split] = dict(rows=sum(seen.values()), unique_normalized_texts=len(seen),
                                       duplicate_rows=sum(seen.values()) - len(seen))
        if split == "train":
            train_counts = seen
        print(f"{split} text audit done after {time.time()-t0:.1f}s", flush=True)
    audit = {"source_counts": source_counts, "duplicates": duplicate_counts,
             "test_rows_with_text_seen_in_train": dict(test_seen_train),
             "reference_eval_id_overlap": len(set(ref.id) & set(ev.id)),
             "reference_eval_text_overlap": len(set(ref.clean_text.map(text_hash)) & set(ev.clean_text.map(text_hash))),
             "dictionary_note": "Provided NRC features use [0,1]; local lx_/w2v_ features use [-1,1]."}

    # Smooth an existing label-free teacher using representations from unlabeled
    # texts. Every text in any evaluation frame is excluded from these teachers.
    ids = set(kept_ids) | set(ev.id) | set(ref.id)
    svd = load_selected_svd(ids)
    tr = train_features.set_index("id").loc[kept_ids]
    yweak = tr[["U1_V", "U1_A"]].to_numpy()
    xt, xv = svd.loc[kept_ids].to_numpy(), svd.loc[ev.id].to_numpy()
    word_cols = 64
    for name, sl in (("word", slice(0, word_cols)), ("word_char", slice(None))):
        # Alpha is chosen against teacher scores only, without any proxy values.
        ridge = RidgeCV(alphas=[1., 10., 100.]).fit(xt[:, sl], yweak)
        preds[f"SVD_{name}_ridge_pseudo_student"] = ridge.predict(xv[:, sl])
        audit[f"ridge_{name}_alpha"] = float(ridge.alpha_)
    # Cosine neighbourhoods within each source limit language/style shortcuts.
    # Both views get equal norm before concatenation, not equal coordinate scale.
    def geometry(x):
        return normalize(np.column_stack([normalize(x[:, :64]), normalize(x[:, 64:])]))
    gt = geometry(xt)
    neighbor_queries = pd.concat([ev[["id", "source"]], ref[["id", "source"]]], ignore_index=True)
    gv = geometry(svd.loc[neighbor_queries.id].to_numpy())
    all_smooth = np.zeros((len(neighbor_queries), 2))
    for source in sorted(ev.source.unique()):
        it = np.flatnonzero(tr.source.eq(source))
        iv = np.flatnonzero(neighbor_queries.source.eq(source))
        knn = NearestNeighbors(n_neighbors=25, metric="cosine", algorithm="brute", n_jobs=2).fit(gt[it])
        dist, ind = knn.kneighbors(gv[iv])
        weight = np.clip(1-dist, 0, 1) ** 4
        all_smooth[iv] = (yweak[it[ind]] * weight[:, :, None]).sum(axis=1) / np.maximum(weight.sum(axis=1)[:, None], 1e-8)
    smooth, smooth_ref = all_smooth[:len(ev)], all_smooth[len(ev):]
    preds["SVD_knn_pseudo_teacher"] = smooth
    # Fixed equal-rank blend; no weights are learned from validation targets.
    e2_ref = e2_scores(ref, ref)
    preds["E2_plus_knn_equal_rank"] = np.column_stack([
        (normal_score(e2_ref[:, j], preds["existing_E2_frozen_reference"][:, j])
         + normal_score(smooth_ref[:, j], smooth[:, j]))/2 for j in range(2)])
    n5 = len(full_eval)
    pred5 = {name: p[:n5] for name, p in preds.items()}
    pred_mock = {name: p[n5:] for name, p in preds.items()}
    # Join labels only after the full prediction construction has completed.
    mock_labels = pd.read_csv(HERE / "validation" / "y_test_1pct_mock.csv").rename(columns={
        "valence_chunks_weighted_mean": "V_proxy", "arousal_chunks_weighted_mean": "A_proxy"})
    full_mock = mock_features.merge(mock_labels, on="id", validate="one_to_one", sort=False)
    assert np.array_equal(full_mock.id.values, mock_features.id.values)
    rows = report(full_eval, pred5, "5k_historical_proxy") + report(full_mock, pred_mock, "mock_test_proxy")
    pd.DataFrame(rows).to_csv(OUT / "fixed_methods_proxy_metrics.csv", index=False)
    outpred = ev[["id", "source"]].copy()
    for name, p in preds.items():
        outpred[f"{name}_V"] = p[:, 0]
        outpred[f"{name}_A"] = p[:, 1]
    outpred.to_parquet(OUT / "uncalibrated_proxy_scores.parquet", index=False)
    audit["unlabeled_teacher_rows"] = len(kept_ids)
    audit["blend_delta_5k"] = clustered_delta(full_eval, pred5)
    audit["blend_delta_mock_test"] = clustered_delta(full_mock, pred_mock)
    audit["runtime_seconds"] = round(time.time()-t0, 1)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    print(pd.DataFrame(rows).query("source == 'all'").round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
