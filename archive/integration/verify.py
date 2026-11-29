"""Independent saved-file checks using ID joins and the MSE identity for CCC."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
COLS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    y = pd.read_csv(ROOT / "Hickathon Work/y_test_1pct_mock_rescaled.csv")
    template = pd.read_csv(ROOT / "Hickathon/Hi!ckathon-Challenge/y_test_zero.csv")
    ref = pd.read_csv(HERE / "candidate_ccc.csv")
    group = pd.read_csv(ROOT / "Hickathon Ashot Work/résultats/02_multiview/evaluation_groups.csv").set_index("id").loc[y.id]
    def read_selected(path, wanted):
        parts = []
        for ch in pd.read_csv(path, usecols=["id", "source", "clean_text"], chunksize=20000):
            q = ch[ch.id.isin(wanted)]
            if len(q):
                parts.append(q)
        result = pd.concat(parts).set_index("id").loc[list(wanted)]
        print("Canonical CSV checked:", path.name, len(result), flush=True)
        return result
    text = read_selected(ROOT / "Hickathon/Hi!ckathon-Challenge/x_test_final.csv", y.id)
    norm = lambda x: re.sub(r"\s+", " ", str(x).casefold()).strip()
    assert text.clean_text.map(norm).equals(group.text_group)
    assert text.source.equals(group.source)
    manual = pd.read_csv(ROOT / "Hickathon Work Codex/manual_V_A_annotation.csv")
    assert not set(manual.id) & set(y.id)
    manual_frame = read_selected(ROOT / "Hickathon/Hi!ckathon-Challenge/x_train_final.csv", manual.id)
    manual_text = manual_frame.clean_text.map(norm)
    overlap = len(set(manual_text) & set(group.text_group))
    assert overlap == 0
    checks = []
    for item in json.loads((HERE / "candidate_manifest.json").read_text()):
        path = Path(item["path"])
        d = pd.read_csv(path)
        assert list(d) == list(template) and d.id.equals(template.id)
        assert len(d) == 372812 and d.id.is_unique
        a = d[COLS].to_numpy()
        assert np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all()
        assert np.max(abs(a.mean(0) - [.485, .518])) < 1e-10
        assert np.max(abs(a.std(0) - [.081, .079])) < 1e-10
        merged = y.merge(d, on="id", suffixes=("_y", "_p"), validate="one_to_one")
        assert len(merged) == len(y) and not merged.isna().any().any()
        for j, (t, col) in enumerate(zip("VA", COLS)):
            yy = merged[col+"_y"].to_numpy()
            original = merged[col+"_p"].to_numpy()
            pp = [.485, .518][j]+[.081, .079][j]*(original-original.mean())/original.std()
            for scope, pred in [("mock_moment_matched", pp), ("full_test_moment_matched", original)]:
                val = 1-np.mean((yy-pred)**2)/(yy.var()+pred.var()+(yy.mean()-pred.mean())**2)
                expected = ref[(ref.name == item["name"]) & (ref.target == t) & (ref.scope == scope)].ccc.item()
                assert abs(val-expected) < 1e-12
        assert sha(path) == item["sha256"]
        checks.append(dict(name=item["name"], schema=True, ids_order=True, finite=True,
                           bounded=True, population_moments=True, independent_ccc=True, hash=True))
    # Compare deployed scores with the archived 04 frozen predictions after common local calibration.
    raw = pd.read_csv(ROOT / "Hickathon Ashot Work/résultats/08_full_test/full_raw.csv").set_index("id").loc[y.id]
    archived = pd.read_csv(ROOT / "Hickathon Ashot Work/résultats/04_teachers/predictions_frozen.csv").set_index("id").loc[y.id]
    differences = {}
    for j, (t, c) in enumerate([("V", "experts_controle_midrank_normal|V|raw"), ("A", "students_complet_sans_B|A|raw")]):
        a, b = raw[f"experts_{t}"].to_numpy(), archived[c].to_numpy()
        dif = [.081, .079][j]*max(abs((a-a.mean())/a.std()-(b-b.mean())/b.std()))
        assert dif < 5e-5
        differences[t] = dif
    out = dict(candidate_checks=checks, deployed_vs_archived_max_local_difference=differences,
               mock_texts_match_main_csv=True, mock_sources_match_main_csv=True,
               manual_rows=len(manual), manual_mock_id_overlap=0, manual_mock_text_overlap=overlap)
    (HERE / "independent_verification.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
