"""Render the audited results as a local report and two static comparison figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SUB = ROOT / "Hickathon/work/submissions/ashot_20261129"


def link(text, path):
    return f"[{text}](<{path}>)"


def num(v, precision=3):
    return "—" if pd.isna(v) else f"{v:.{precision}f}"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def main():
    board = pd.read_csv(HERE / "leaderboard_overview.csv")
    evaluation = pd.read_csv(HERE / "evaluation_ccc.csv")
    candidate = pd.read_csv(HERE / "candidate_ccc.csv")
    boot = pd.read_csv(HERE / "bootstrap_ccc.csv")
    delta = pd.read_csv(HERE / "paired_bootstrap_deltas.csv")
    source = pd.read_csv(HERE / "source_ccc.csv")
    checks = pd.read_csv(HERE / "submission_checks.csv")
    audit = json.loads((HERE / "audit.json").read_text())
    archive = pd.read_csv(HERE / "ashot_all_models_ccc.csv")
    manifest = json.loads((HERE / "candidate_manifest.json").read_text())

    def value(name, t, scope="mock_moment_matched"):
        return evaluation.query("name == @name and target == @t and scope == @scope").ccc.item()

    # The catalogue distinguishes prepared candidates from actual submissions.
    catalog = board.copy()
    catalog["status"] = "historical_submitted"
    new = []
    for item in manifest:
        name = item["name"]
        new.append(dict(file=name+".csv", status="prepared_not_submitted", resolved_path=item["path"],
                        sha256=item["sha256"], rows=372812, mock_ccc_V=value(name, "V"),
                        mock_ccc_A=value(name, "A"), mean_V=.485, sd_V=.081, mean_A=.518, sd_A=.079,
                        full_calibrated_mock_ccc_V=value(name, "V", "full_test_moment_matched"),
                        full_calibrated_mock_ccc_A=value(name, "A", "full_test_moment_matched")))
    pd.concat([catalog, pd.DataFrame(new)], ignore_index=True).to_csv(HERE / "submission_catalog.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    labels = board.file.str.replace(".csv", "", regex=False).str.replace("submission_", "", regex=False)
    fig, axes = plt.subplots(1, 2, figsize=(15, 10), sharey=True, layout="constrained")
    for ax, t, official, title in zip(axes, "VA", ["lb_valence", "lb_arousal"], ["Valence", "Arousal"]):
        yy = np.arange(len(board))
        ax.scatter(board[f"mock_ccc_{t}"], yy+.12, s=40, color="#dc8b24", label="proxy CCC after moment matching", zorder=3)
        ax.scatter(board[official], yy-.12, s=40, color="#28678e", label="Recorded leaderboard CCC", zorder=3)
        for i, row in board.iterrows():
            if pd.notna(row[official]):
                ax.plot([row[official], row[f"mock_ccc_{t}"]], [i-.12, i+.12], color="#cbd1d5", lw=1)
        ax.set(xlim=(0, .93), xlabel="Lin's CCC", title=title)
        ax.set_yticks(yy, labels)
        ax.grid(axis="x", color="#e5e9eb")
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Submitted scores and the rescaled validation proxy\nHistorical leaderboard files retain their original submitted scales", fontsize=14)
    fig.savefig(HERE / "leaderboard_comparison.png", dpi=170)
    plt.close(fig)

    names = [m["name"] for m in manifest] + ["ensemble_direct_trees.csv", "ensemble_manual_oof_simplex.csv", "pred_test_v3_manual_blend.csv"]
    short = ["01  Ashot identity", "02  Ashot tanh A", "03  Trees 75% + Ashot 25%", "04  Simplex 75% + Ashot 25%",
             "Existing tree ensemble", "Existing simplex ensemble", "Best-valence leaderboard file"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, layout="constrained")
    for ax, t, title in zip(axes, "VA", ["Valence", "Arousal"]):
        for i, name in enumerate(names):
            r = boot[(boot.name == name) & (boot.target == t)].iloc[0]
            color = "#267a73" if i < 4 else "#657787"
            ax.errorbar(r.ccc, i, xerr=[[r.ccc-r.low], [r.high-r.ccc]], fmt="o", color=color, capsize=3)
            ax.text(r.high+.006, i, f"{r.ccc:.3f}", va="center", fontsize=9)
        ax.set_yticks(np.arange(len(names)), short)
        ax.set(title=title, xlabel="Lin's CCC with 95% text-group bootstrap interval")
        ax.set_xlim((.47, .82) if t == "V" else (.72, .9))
        ax.grid(axis="x", color="#e5e9eb")
    axes[0].invert_yaxis()
    fig.suptitle("Four prepared submissions compared with existing models\n3,728 proxy rows with prescribed prediction moments", fontsize=13)
    fig.savefig(HERE / "candidate_comparison.png", dpi=180)
    plt.close(fig)

    leaderboard_rows = [[r.file, num(r.lb_valence, 2), num(r.lb_arousal, 2), num(r.mock_ccc_V), num(r.mock_ccc_A)]
                        for r in board.itertuples()]
    cand_rows = []
    for item in manifest:
        n = item["name"]
        vv, aa = value(n, "V"), value(n, "A")
        cand_rows.append([link(n+".csv", item["path"]), num(vv, 6), num(aa, 6), num((vv+aa)/2, 6),
                          num(value(n, "V", "full_test_moment_matched"), 6)+" / "+num(value(n, "A", "full_test_moment_matched"), 6)])
    changes = [[r.candidate, r.target, f"{r.delta:+.6f}", f"[{r.low:+.6f}, {r.high:+.6f}]"] for r in delta.itertuples() if r.target == "A" or r.candidate.endswith("experts25")]
    sr = []
    for n in ["ashot_02_experts_tanh_A", "ashot_03_trees75_experts25", "ashot_04_simplex75_experts25", "pred_test_v3_manual_blend.csv"]:
        d = source[(source.name == n) & (source.target == "A")].set_index("source")
        sr.append([n, *[num(d.loc[s, "ccc"]) for s in ["assemblee", "senat", "uk_commons", "us_congress"]]])

    # Reference actual models rather than repeated controls when describing an experiment's result.
    def ac(exp, model, t):
        d = archive[(archive.experiment == exp) & (archive.model == model) & (archive.target == t)]
        return num(d.ccc.item())

    methods = [
        ["02 multiview", "Family-balanced teachers and Ridge students outside the teacher family; native word and character SVD.",
         ac("02_multiview", "ablation_sans_E", "V"), ac("02_multiview", "ablation_sans_B", "A"), "Separate ablations per axis. Raw archived scores are recalibrated locally here; these are not the README's ref-scaled CCC values."],
        ["03 two feature alternatives", "Fixed directional pairs, beta-binomial exclamation smoothing, lexical and procedural factors and interactions.",
         ac("03_two_feature", "two_latent_V", "V"), ac("03_two_feature", "interaction_A", "A"), "Shown: two-latent V and interaction A. They do not reproduce the historical proxy-fitted pair and trail the experts."],
        ["04 teachers", "Ridge alpha 10. V uses eight Gaussian-midrank experts; A uses seven uniform-midrank experts, dropping expert B while retaining NRC teaching anchors.",
         ac("04_teachers", "experts_controle_midrank_normal", "V"), ac("04_teachers", "students_complet_sans_B", "A"), "Core deployable models. Removing NRC from the teacher is a different operation from removing the NRC student from fusion."],
        ["05 latent factors", "PCA, MFA, FA, ICA, ridge CCA and GCCA. Orient unlabeled factors using feature-based emotional anchors.",
         ac("05_latent", "ACP_orientation_ancres", "V"), ac("05_latent", "ICA_orientation_ancres", "A"), "Best new latent per axis is below 04. Unsupervised variance or covariance does not identify an emotional axis by itself."],
        ["06 discourse regimes", "Heuristic French and English anchors train a logistic gate on GloVe and word and character SVD; mix six regime experts.",
         ac("06_regimes", "regime_fusion", "V"), ac("06_regimes", "regime_fusion", "A"), "Regime fusion trails the global expert control (0.526 / 0.759). Gate probabilities have no human regime validation."],
        ["07 chunks", "Sparse word and character students learn document teachers, then score 40-word or sentence chunks; test weighted, extreme and other pooling.",
         ac("07_chunks", "sentences_fusion_document", "V"), ac("07_chunks", "words_fusion_document", "A"), "Best document/chunk fusion per axis still trails 04. No evidence that this is the organizers' chunk scorer."],
        ["08 full test", "Reconstruct and check native SVD basis, deploy 04 on 372,812 test rows, calibrate on full test.",
         num(value("ashot08_experts_candidate", "V")), num(value("ashot08_experts_candidate", "A")), "Expert-only results shown. Legacy ensembles also include the proxy-trained two-feature model and are excluded from new submissions."],
        ["09 directed teacher student matrix", "63 directed family pairs, Ridge; assess pseudo-target reconstruction separately from emotional CCC.",
         ac("09_matrix", "matrix_all", "V"), ac("09_matrix", "matrix_all", "A"), "All-pairs fusion matches but does not improve 04. English rhetoric G alone teaches an A student fusion scoring 0.753."],
        ["10 probabilistic teacher", "One-factor family reliability weights and redundancy controls; students and teacher/student fusion.",
         ac("10_probabilistic", "factor_precision_0.5_fusion", "V"), ac("10_probabilistic", "factor_precision_0.5_fusion", "A"), "Shown: delta 0.5 fusion. Strong A degradation versus conventional experts; the dominant common factor is poorly aligned with proxy emotion."],
        ["11 sparse valence", "Native word and character TF-IDF without SVD, 60,000 terms per view, Ridge alpha 10 on feature-based teachers.",
         ac("11_valence", "char_complet", "V"), "—", "Character full-teacher student beats its word counterpart (0.500) but trails multiview V (0.534). More dimensions alone do not solve V."],
        ["12 output transforms", "Identity, uniform/Gaussian ranks, tanh, arcsinh, logistic and score-fitted Yeo–Johnson; affine calibration afterward.",
         ac("12_outputs", "experts_controle_midrank_normal_identity", "V"), ac("12_outputs", "students_complet_sans_B_tanh", "A"), "Local tanh normalization gives A 0.799530. Applying the transform on full test, then matching mock moments, gives 0.799072; the scope explains the difference."],
        ["13 residual text analysis", "Descriptive comparisons of two-feature and expert errors, length/coverage/source groups and example speeches.", "—", "—", "Diagnostic use of proxy targets only. No error-driven gate or learned weight is fitted in this integration."],
        ["14 reverse analysis", "Reconstruct exclamations, title case and native SVD02 from other feature families; inspect residual signals.",
         ac("14_reverse", "titlecase_reconstruit", "V"), ac("14_reverse", "exclamations_reconstruit", "A"), "Individual reconstructed features shown. Reconstruction fidelity is not emotional accuracy; native SVD02 is not the historical translated-text axis."],
    ]
    dist_rows = [[r.name, r.target, f"{r.mean:.12f}", f"{r.sd:.12f}", f"[{r.min:.6f}, {r.max:.6f}]"] for r in checks.itertuples()]
    evidence = [
        ("Full submission catalogue", HERE / "submission_catalog.csv"),
        ("Leaderboard scores with original moments and file provenance", HERE / "leaderboard_overview.csv"),
        ("All 519 archived Ashot signals evaluated with the required CCC", HERE / "ashot_all_models_ccc.csv"),
        ("Every full-file evaluation and both calibration scopes", HERE / "evaluation_ccc.csv"),
        ("Grouped bootstrap intervals and paired differences", HERE / "paired_bootstrap_deltas.csv"),
        ("Per-source CCC", HERE / "source_ccc.csv"),
        ("Independent verification of saved files and canonical input CSVs", HERE / "independent_verification.json"),
        ("Input hashes and audit inventory", HERE / "audit.json"),
        ("Recipes and submission hashes", HERE / "candidate_manifest.json"),
        ("Reproducible analysis", HERE / "analyze.py"),
        ("Independent verifier", HERE / "verify.py"),
    ]
    report = f"""# Parliamentary sentiment submissions and Ashot integration

The current leaderboard leaders are **Valence 0.63** from `pred_test_v3_manual_blend.csv` and **Arousal 0.60** from `two_feature_rescaled.csv`. Ashot's strongest transferable result is the multiview expert architecture with **tanh shaping for arousal**. Four new submission files are prepared. The two blends reach approximately **V 0.699 / A 0.845** on the required rescaled validation proxy. Their arousal gains over their own existing components are positive in grouped bootstrap comparisons; they do not beat the current best file's proxy result of **0.737 / 0.856**.

Coverage: all **20 leaderboard entries**, all **519 raw archived Ashot prediction signals**, the **11 supplied notebooks**, their shared Python files, and the result folders for experiments **02 through 14**. Date: **29 November 2026, Europe/Paris**. The new files are prepared locally and have not been submitted.

## Evaluation and calibration

The only evaluation targets are the 3,728 rows of {link('y_test_1pct_mock_rescaled.csv', ROOT/'Hickathon Work/y_test_1pct_mock_rescaled.csv')}. All four copies found in the workspace have identical SHA-256 hashes. The actual target file has V mean **0.4847**, population SD **0.0811**, and A mean **0.5181**, population SD **0.0788**. Those values are left intact. Predictions always use the prescribed **V 0.485 / 0.081** and **A 0.518 / 0.079**.

For score s, calibration is `mu + sd * (s - mean(s)) / std(s, ddof=0)`. Lin's CCC is `2*cov(y,p) / (var(y)+var(p)+(mean(y)-mean(p))**2)`, using population moments. No proxy values fit models, shapes, or blend weights in this integration.

Two scopes are explicit. **Mock moment matched** is the primary comparison: join by ID, rescale the 3,728 predictions to the prescribed moments, then calculate CCC. **Full test moment matched** describes the actual submission: rescale across all 372,812 predictions, then evaluate its unchanged values on the proxy IDs. The latter is included beside each new candidate. The differences are small but these procedures are not interchangeable. Per-source diagnostics subset the common mock-calibrated vector; they do not impose the global target moments separately on each parliament.

The 3,728 evaluation rows contain **3,446 normalized-text groups**. Uncertainty uses 1,000 paired resamples of complete text groups, seed 20261129. Models and recipe weights remain fixed; predictions are moment matched within each resample, as in the primary estimator. These intervals measure sampling variation within this proxy set. They do not include repeated architecture selection on proxy or uncertainty about the hidden labels.

## All submitted files

The leaderboard columns below reproduce the supplied score log. Missing entries mean that no score was recorded for that axis. The proxy columns are newly recomputed after the required prediction rescaling; they are not retrospective leaderboard scores.

{table(['File', 'Leaderboard V', 'Leaderboard A', 'Rescaled mock V', 'Rescaled mock A'], leaderboard_rows)}

`arousal_ridge_stack_nrc.csv` contains a constant zero Valence placeholder. It cannot be rescaled to nonzero SD, so that axis is excluded from local evaluation rather than turned into a fabricated predictor.

![Historical scores and rescaled proxy CCC]({HERE/'leaderboard_comparison.png'})

### What the submission history establishes

**Calibration was the largest early gain.** The original two-feature file scored 0.43 / 0.23, and its better-calibrated version scored 0.54 / 0.60. All four versions have the same mock result after common affine normalization, **0.596 / 0.731**. Their public-score changes therefore reflect scale changes, subject to the scorer using the same hidden subset. The historical `two_feature_rescaled.csv` itself is centered at **0.500** on both axes, with SD **0.078 V / 0.070 A**; its name does not mean it already matches today's prescribed moments.

**Recent model improvements are real on the recorded leaderboard, but differ by target.** `submission_ens_e.csv` and the manual-OOF simplex ensemble both reach V 0.61. The manual Ridge/LightGBM blend reaches V 0.63 and A 0.59. PCA64 reaches only V 0.51, while DAE32 RBF reaches A 0.52 and direct Extra Trees A 0.55. The manually supervised multiview models are stronger V candidates than the tested compact standalone representations.

**Higher proxy CCC does not guarantee higher leaderboard CCC.** The two-feature A predictor scores 0.731 locally and 0.60 publicly; the manual blend scores 0.856 locally and 0.59 publicly. The known moments remove one source of error but cannot make the proxy's contextual judgments identical to the organizers' targets. No numeric leaderboard forecast is inferred from the new local scores.

`pred_test_v3_candidate.csv` is also still on its old hedge scale: actual V mean/SD **0.492524 / 0.127996**, A **0.470015 / 0.148611**. Its recorded A 0.41 is not a fair comparison with already moment-matched files. This audit evaluates it after the prescribed rescaling but does not replace its submitted artifact.

### Training provenance that changes the integration

The historical {link('two-feature script', ROOT/'Hickathon/work/two_feature_submission.py')} explicitly fits quantile transforms and OLS weights on approximately **15,000 proxy-labelled rows**. The {link('approach note', ROOT/'Hickathon/work/TWO_FEATURE_APPROACH.md')} confirms this. This differs from the stated current no-proxy-training protocol. Historical results remain in the comparison, but **none of the four new candidates incorporates those predictions**. The later isotonic two-feature variant likewise uses proxy targets and is excluded.

The two existing components used in the new blends are `ensemble_direct_trees.csv` and `ensemble_manual_oof_simplex.csv` from the Codex experiment. Their final supervised models and ensemble-weight fitting use **622 manual annotations**, rather than proxy. The direct ensemble combines all-feature Ridge, Extra Trees and shallow LightGBM. The simplex ensemble uses nonnegative weights fitted to manual out-of-fold predictions and includes feature-based representations and GloVe-based pooling models. Neither component needs a pretrained transformer.

The existing `submission_ens_e.csv` and current best manual-blend file use token features from transformers trained from scratch, according to their source reports and scripts. They are retained as historical comparators, not imported into the new recipes. The files named `pred_test_manual_blend.csv` and `pred_test_v3_manual_blend.csv` are byte-identical, so the latter's name should not be interpreted as proof of a separate v3-composite fusion.

Independent joins against the canonical TRAIN/TEST CSVs confirm **zero overlapping IDs and zero identical normalized texts between the 622 manual annotation rows and the proxy evaluation rows**.

## Ashot experiment review

The shared implementation samples 59,644 unlabeled TRAIN rows, split by normalized text into **45,984 fit** and **13,660 reference** rows. Feature transforms, native-language word/character TF-IDF and SVD, and Ridge students fit on the fit partition. Family composites provide linguistic pseudo-targets. Students omit their own teaching family. This prevents direct same-family teaching, although the supplied feature families remain correlated. proxy target values are read after predictions are frozen in the shared evaluation code.

V uses eight Gaussian-midrank experts. A uses seven uniform-midrank experts: NRC remains in the teaching composite while its own student is omitted from the final fusion. Native E/I coordinates and the older translated-text SVD are different feature spaces and are not substituted for one another.

The table reports newly harmonized CCC from frozen raw predictions. Different best model choices for the two axes are identified in the notes. Full per-model values are in {link('the 519-signal audit', HERE/'ashot_all_models_ccc.csv')}.

{table(['Experiment', 'Method actually represented', 'Mock V CCC', 'Mock A CCC', 'Finding and limit'], methods)}

**The tanh result reproduces on full predictions.** Recomputing the legacy 08 blend with tanh after its A fusion gives full-test-calibrated CCC **V {value('ashot08_legacy_ensemble_tanh_diagnostic','V','full_test_moment_matched'):.6f} / A {value('ashot08_legacy_ensemble_tanh_diagnostic','A','full_test_moment_matched'):.6f}**, matching the handover's approximately 0.61122 / 0.80779. This is an audit result only because it contains the proxy-trained historical pair. Expert-only full-test tanh gives **A {value('ashot_02_experts_tanh_A','A','full_test_moment_matched'):.6f}** and is exported.

The improvement comes from reshaping the score relationship before restoring the same mean and variance. It is not simply a reduction in final dispersion. Tanh does not provide a useful V improvement in the archived results, so V stays on its identity shape. The coefficient is fixed at one; no lambda search is performed.

### Reproduction gaps and documentation differences

The supplied folder lacks **`schema.py`**, **`research_next.py`**, the original `processed/benchmark_cache`, and notebooks **02 and 03**, although their frozen results are present. Therefore it is not a complete package for rerunning every training cell. Full-test 08 predictions and its model bundle are present, and the new standalone integration reproduces the exports directly from frozen predictions without those missing modules.

The deployed 08 experts agree with the archived 04 experts after common calibration: maximum V/A differences are below **0.00005** on the mock rows, independently verified here. This validates use of the full prediction archive without mixing SVD bases. It does not claim an independent retraining reproduction.

The handover says some 11/12 CSVs were absent in the archives reviewed at that time; **they are present in this workspace** and all were included. Also, original experiment 02 used reference-score calibration, so its published CCC values differ from the newly harmonized mock CCC. These are scope differences rather than evidence of better retraining. The A expert's local-normalization tanh result of 0.799530 and the deployed-scope result of 0.799072 likewise use different normalization before the nonlinear transform.

## Four new submission files

Each recipe was fixed before its evaluation; no blend-weight search was performed. Let `z` standardize over the complete test prediction vector. `E_V` and `E_A` are Ashot's 08 expert-only scores, and `H_A = z(tanh(z(E_A)))`.

1. **01 identity:** V uses `z(E_V)`; A uses `z(E_A)`. This is the expert-only control.
2. **02 tanh A:** the same V and `H_A` for A. This directly tests the useful output shape.
3. **03 trees blend:** 75% standardized direct-tree-ensemble score plus 25% standardized Ashot score, per target; the Ashot A component is `H_A`.
4. **04 simplex blend:** the same fixed 75/25 construction using the manual-OOF simplex ensemble. It incorporates Ashot while retaining most of a publicly tested V model.

After fusion, each complete vector is mapped to the known moments. Tanh is applied to the Ashot A component **before blending** in 03/04, not to the entire blended model. All predictions stay within [0,1], so **no clipping** is required.

{table(['Prepared file', 'Mock V CCC', 'Mock A CCC', 'Mean of V and A', 'Actual file CCC V / A'], cand_rows)}

The mean column is an equal-weight summary for comparison only; it does not assert the organizers' aggregation rule.

![Candidate CCC and uncertainty]({HERE/'candidate_comparison.png'})

### Improvements and uncertainty

{table(['Candidate', 'Target', 'CCC change against its component or control', '95% paired group interval'], changes)}

The new blends improve A over their own components by about **0.014–0.015**. The V changes are small and their intervals include zero. Neither blend establishes an improvement over the current best manual-blend file on this proxy. The two new blends are themselves very similar: full-test A prediction correlation is approximately **0.996**. Their fourth decimal CCC difference is not a reason to prefer one scientifically.

### Parliament differences

{table(['Model', 'Assemblée A CCC', 'Sénat A CCC', 'Commons A CCC', 'Congress A CCC'], sr)}

Ashot's A tanh score is strong in the French chambers and Congress but weaker in Commons. The hybrids improve their parent models mainly outside Commons, while the existing best file retains a substantial Commons advantage. This is a useful target for future human annotation and teacher design; the error groups are not used to fit a proxy-dependent routing rule here.

### Submission priority

Try **04 simplex blend** first: it retains most of a previously submitted model and adds the independent Ashot signal. **02 pure experts with tanh** is the more distinct alternative, especially for an arousal-only submission. **03** is a closely related reserve. **01** is an ablation control for determining whether tanh helps on the real scorer. All four are valid full-schema files, but there is little reason to spend a scarce submission budget on both nearly identical hybrids before receiving one result.

For a V-only attempt, the recorded best existing file remains a stronger candidate than Ashot's experts on both available comparisons. These exports provide an alternative modeling hypothesis and a direct A shape experiment; their proxy scores should not be represented as guaranteed leaderboard gains.

## File validation and reproducibility

All four saved CSVs have exactly **372,812 unique IDs**, in template order, with columns `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`. Every value is finite and in [0,1]. Saved-file means and population SDs agree with the prescribed values to better than **1e-10** after decimal serialization.

{table(['File stem', 'Target', 'Saved mean', 'Saved population SD', 'Range'], dist_rows)}

The independent verifier uses an ID merge and the algebraically equivalent MSE form of CCC to check both reported scopes from the serialized files. It also checks main-CSV text/source alignment, manual/proxy separation, expert reproduction, and submission hashes. Input artifacts and the original leaderboard score log are unchanged. Existing diagnostic scripts that train on proxy were not executed. No GPU or SSH session was needed.

Reproduce from the project root:

```bash
.venv/bin/python Hickathon/work/analysis/ashot_integration_20261129/analyze.py
.venv/bin/python Hickathon/work/analysis/ashot_integration_20261129/verify.py
.venv/bin/python Hickathon/work/analysis/ashot_integration_20261129/make_report.py
```

The analysis needs NumPy, pandas and SciPy; the figures also need matplotlib. The verifier reads the canonical CSVs directly and does not require a Parquet engine. Environment versions and input SHA-256 fingerprints are recorded in the audit. Reproduction writes only the new integration and submission directories.

Evidence and reusable outputs:

""" + "\n".join(f"- {link(text, path)}" for text, path in evidence) + "\n"
    (HERE / "REPORT.md").write_text(report)
    summary = """# Prepared Ashot submissions

Four CSV files are ready, each with 372,812 template-ordered IDs and exact prescribed population moments.
They are prepared locally and have not been submitted. The original leaderboard log is unchanged.

""" + table(["File", "Mock V CCC", "Mock A CCC", "Mean CCC", "Actual file CCC V / A"], cand_rows) + "\n\n" + link("Full report with recipes, historical scores and validation", HERE / "REPORT.md") + "\n"
    (SUB / "README.md").write_text(summary)
    print("Saved report, catalogue, submission readme and two comparison figures.")


if __name__ == "__main__":
    main()
