# The two-feature submission

Each target is predicted from just two columns, combined linearly and then rescaled for Lin's CCC.

**Features**
- **Arousal:** `native_exclamation_sentence_fraction`, the share of sentences with "!", and `tfidf_svd_02`.
  `tfidf_svd_02` is a rebuilt TF-IDF+SVD coordinate. Its positive end is chair procedure ("has the floor",
  "explanation of vote"); its negative end is the function words of argued speech. Exclamations raise arousal
  and procedure lowers it.
- **Valence:** `stu_V` and `native_titlecase_word_fraction`. `stu_V` is our TF-IDF student, trained without
  labels on the lexicon composite.
  - A provided-columns-only variant uses `nrc_V_q10`, the 10th percentile of NRC word valence, and
    `native_negations_density`.

**Pair selection.** Every pair of available columns was scored on half of the proxy-labelled rows. The winning pair
was then checked on the other half.

**Steps**
1. **Rank-normalise.** A quantile transform maps each column onto a normal distribution. This tames skewed
   columns, such as the exclamation share, which is zero for most rows.
2. **Fit two weights.** Ordinary least squares on 15k proxy-labelled training rows, with an intercept.
3. **Rescale for CCC.** CCC penalises a wrong mean and spread as well as a wrong ranking, while least squares
   shrinks predictions toward the mean. So the predictions are standardised and mapped onto the labels' mean
   and SD, then clipped to [0, 1].
4. **Apply to test.** The same transforms and weights are applied to all 372,812 test ids. `tfidf_svd_02` comes
   from the rebuilt features; `stu_V` comes from the saved student model.

**Results** (CCC on 3,728 mock proxy test labels)

| Target | CCC |
|---|---|
| Arousal | 0.73 |
| Valence | 0.60 |
| Valence, provided-only variant | 0.47 |

**Caveat.** The weights and the output scale come from proxy labels, so the method is only as good as proxy is a
stand-in for the organizers' scorer. The scale matters most for arousal.

Code: `two_feature_submission.py`.
