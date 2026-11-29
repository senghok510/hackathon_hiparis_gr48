# All parliamentary speech clustering results

121 configurations. Each row describes one fitted clustering model. Seed repeats are separate sensitivity checks. Silhouette uses a fixed sample of up to 1,500 fit-disjoint validation rows. Source and length AMI describe associations, not semantic quality. Length is binned into deciles within the view.

BIC values are comparable only within the same representation and fit sample. All main fits converged. Full covariance GMMs were tested only at k 8 and 16 on three pooled representations.

## Combined features PCA 32

PCA of 214 original numeric features plus 128 rebuilt word/character SVD coordinates. Standardized and clipped before PCA. All distinct speeches.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 4 | -0.022 | 0.206 | 0.250 | 30214 | 3.9 | 3872823 | — |
| Diagonal GMM | 8 | 0.006 | 0.232 | 0.265 | 1920 | 6.4 | 3812225 | — |
| Diagonal GMM | 16 | 0.043 | 0.323 | 0.308 | 1953 | 13.1 | 3683211 | 0.728 |
| Diagonal GMM | 32 | 0.059 | 0.318 | 0.283 | 608 | 23.3 | 3565455 | — |
| Diagonal GMM | 64 | 0.063 | 0.300 | 0.270 | 277 | 48.4 | 3455000 | — |
| Full covariance GMM | 8 | 0.011 | 0.399 | 0.224 | 4458 | 6.7 | 3313211 | — |
| Full covariance GMM | 16 | 0.015 | 0.358 | 0.236 | 3009 | 13.6 | 3167632 | — |
| Minibatch k-means | 4 | 0.040 | 0.157 | 0.307 | 14279 | 3.6 | — | — |
| Minibatch k-means | 8 | 0.062 | 0.327 | 0.291 | 3920 | 6.3 | — | — |
| Minibatch k-means | 16 | 0.086 | 0.325 | 0.285 | 1455 | 12.3 | — | 0.439 |
| Minibatch k-means | 32 | 0.082 | 0.316 | 0.277 | 1317 | 24.7 | — | — |
| Minibatch k-means | 64 | 0.076 | 0.289 | 0.273 | 372 | 46.2 | — | — |
| Minibatch k-means | 128 | 0.070 | 0.282 | 0.271 | 166 | 91.9 | — | — |
| Full k-means | 32 | 0.096 | 0.327 | 0.281 | 765 | 21.8 | — | — |

## Longer speeches in cached word SVD 64

Cached English-space word SVD, restricted to speeches with at least 40 word tokens, then L2 normalized.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 4 | 0.097 | 0.497 | 0.074 | 16756 | 3.8 | -4626434 | — |
| Diagonal GMM | 8 | 0.074 | 0.426 | 0.082 | 3446 | 7.1 | -4935666 | — |
| Diagonal GMM | 16 | 0.068 | 0.392 | 0.073 | 2054 | 14.8 | -5144970 | 0.621 |
| Diagonal GMM | 32 | 0.033 | 0.369 | 0.082 | 1374 | 29.3 | -5308500 | — |
| Diagonal GMM | 64 | 0.026 | 0.336 | 0.081 | 103 | 54.9 | -5460547 | — |
| Full k-means | 4 | 0.129 | 0.640 | 0.032 | 3888 | 3.3 | — | — |
| Full k-means | 8 | 0.110 | 0.422 | 0.061 | 3693 | 7.2 | — | — |
| Full k-means | 16 | 0.104 | 0.371 | 0.056 | 2028 | 14.1 | — | 0.954 |
| Full k-means | 32 | 0.087 | 0.367 | 0.068 | 440 | 26.9 | — | — |
| Full k-means | 64 | 0.055 | 0.326 | 0.068 | 284 | 54.5 | — | — |
| Full k-means | 128 | 0.036 | 0.296 | 0.071 | 80 | 111.5 | — | — |

## Longer speeches with source means removed

At least 40 word tokens. Subtract the corresponding parliament’s mean word-SVD vector, then L2 normalize. This removes source means, not all source information.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 4 | 0.055 | 0.087 | 0.041 | 3302 | 3.3 | -3035639 | — |
| Diagonal GMM | 8 | 0.043 | 0.258 | 0.065 | 3315 | 7.0 | -3205030 | — |
| Diagonal GMM | 16 | 0.058 | 0.337 | 0.057 | 2500 | 14.5 | -3371181 | 0.484 |
| Diagonal GMM | 32 | 0.027 | 0.311 | 0.071 | 385 | 28.9 | -3539767 | — |
| Diagonal GMM | 64 | 0.026 | 0.300 | 0.082 | 205 | 56.1 | -3664047 | — |
| Full k-means | 4 | 0.071 | 0.059 | 0.081 | 3861 | 3.3 | — | — |
| Full k-means | 8 | 0.072 | 0.161 | 0.089 | 3776 | 7.1 | — | — |
| Full k-means | 16 | 0.085 | 0.250 | 0.071 | 1901 | 14.2 | — | 0.650 |
| Full k-means | 32 | 0.080 | 0.276 | 0.090 | 998 | 30.0 | — | — |
| Full k-means | 64 | 0.054 | 0.267 | 0.092 | 507 | 58.3 | — | — |
| Full k-means | 128 | 0.043 | 0.269 | 0.094 | 252 | 115.8 | — | — |

## GloVe 50

Original supplied GloVe means, L2 normalized. All distinct speeches. French uses the authors’ supplied English-space features.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 4 | 0.099 | 0.072 | 0.223 | 14658 | 3.4 | -6229906 | — |
| Diagonal GMM | 8 | 0.054 | 0.106 | 0.213 | 5132 | 6.1 | -6386757 | — |
| Diagonal GMM | 16 | 0.051 | 0.131 | 0.216 | 1913 | 9.7 | -6512378 | 0.520 |
| Diagonal GMM | 32 | 0.022 | 0.139 | 0.219 | 817 | 18.6 | -6620370 | — |
| Diagonal GMM | 64 | 0.029 | 0.141 | 0.214 | 122 | 32.4 | -6699116 | — |
| Full covariance GMM | 8 | 0.163 | 0.126 | 0.247 | 1576 | 3.8 | -7297222 | — |
| Full covariance GMM | 16 | 0.113 | 0.154 | 0.238 | 982 | 5.9 | -7278792 | — |
| Minibatch k-means | 4 | 0.084 | 0.068 | 0.111 | 8172 | 3.2 | — | — |
| Minibatch k-means | 8 | 0.055 | 0.100 | 0.146 | 4311 | 6.1 | — | — |
| Minibatch k-means | 16 | 0.051 | 0.109 | 0.134 | 402 | 9.8 | — | 0.425 |
| Minibatch k-means | 32 | 0.027 | 0.119 | 0.138 | 69 | 19.4 | — | — |
| Minibatch k-means | 64 | 0.011 | 0.130 | 0.149 | 148 | 43.3 | — | — |
| Minibatch k-means | 128 | -0.000 | 0.130 | 0.153 | 3 | 81.4 | — | — |
| Full k-means | 32 | 0.022 | 0.131 | 0.153 | 288 | 21.1 | — | — |

## Native Barlow latent 32

Previously trained self-supervised encoder of original features plus native-language SVD. Latent coordinates standardized. All distinct speeches.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 4 | -0.012 | 0.093 | 0.157 | 11849 | 3.5 | 2170788 | — |
| Diagonal GMM | 8 | 0.041 | 0.168 | 0.216 | 2773 | 5.2 | 2005122 | — |
| Diagonal GMM | 16 | 0.098 | 0.242 | 0.275 | 1008 | 8.9 | 1776940 | 0.446 |
| Diagonal GMM | 32 | 0.182 | 0.258 | 0.275 | 510 | 17.6 | 1500080 | — |
| Diagonal GMM | 64 | 0.184 | 0.264 | 0.273 | 364 | 44.1 | 1144666 | — |
| Minibatch k-means | 4 | 0.045 | 0.020 | 0.056 | 1082 | 1.9 | — | — |
| Minibatch k-means | 8 | -0.028 | 0.130 | 0.187 | 649 | 3.9 | — | — |
| Minibatch k-means | 16 | 0.062 | 0.152 | 0.209 | 653 | 8.0 | — | 0.198 |
| Minibatch k-means | 32 | 0.195 | 0.300 | 0.258 | 447 | 16.9 | — | — |
| Minibatch k-means | 64 | 0.228 | 0.274 | 0.272 | 225 | 38.2 | — | — |
| Minibatch k-means | 128 | 0.184 | 0.259 | 0.267 | 137 | 91.4 | — | — |

## Native English SVD 32

Earlier native English word TF-IDF/SVD, L2 normalized. All distinct English speeches.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 4 | 0.091 | 0.429 | 0.180 | 6104 | 3.4 | -1454692 | — |
| Diagonal GMM | 8 | 0.088 | 0.408 | 0.185 | 5174 | 7.3 | -1615852 | — |
| Diagonal GMM | 16 | 0.122 | 0.323 | 0.169 | 751 | 12.4 | -1784313 | 0.547 |
| Diagonal GMM | 32 | 0.136 | 0.299 | 0.202 | 385 | 25.5 | -1976699 | — |
| Diagonal GMM | 64 | 0.121 | 0.259 | 0.205 | 203 | 50.2 | -2157498 | — |
| Minibatch k-means | 4 | 0.101 | 0.520 | 0.188 | 11310 | 3.5 | — | — |
| Minibatch k-means | 8 | 0.109 | 0.347 | 0.174 | 1911 | 5.7 | — | — |
| Minibatch k-means | 16 | 0.145 | 0.325 | 0.149 | 2516 | 13.5 | — | 0.530 |
| Minibatch k-means | 32 | 0.147 | 0.290 | 0.175 | 664 | 26.5 | — | — |
| Minibatch k-means | 64 | 0.157 | 0.254 | 0.182 | 24 | 50.6 | — | — |
| Minibatch k-means | 128 | 0.140 | 0.221 | 0.181 | 116 | 110.5 | — | — |
| Full k-means | 16 | 0.158 | 0.323 | 0.162 | 929 | 12.6 | — | 0.595 |
| Full k-means | 32 | 0.168 | 0.295 | 0.175 | 664 | 26.0 | — | — |
| Full k-means | 64 | 0.164 | 0.249 | 0.186 | 411 | 53.0 | — | — |

## Native French SVD 32

Earlier native French word TF-IDF/SVD, L2 normalized. All distinct French speeches.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 4 | 0.095 | 0.016 | 0.190 | 9094 | 3.6 | -1322848 | — |
| Diagonal GMM | 8 | 0.089 | 0.044 | 0.218 | 2660 | 6.3 | -1451679 | — |
| Diagonal GMM | 16 | 0.088 | 0.041 | 0.202 | 758 | 12.9 | -1618923 | 0.855 |
| Diagonal GMM | 32 | 0.087 | 0.042 | 0.215 | 229 | 25.6 | -1797007 | — |
| Diagonal GMM | 64 | 0.088 | 0.044 | 0.226 | 86 | 51.5 | -1964880 | — |
| Minibatch k-means | 4 | 0.174 | 0.026 | 0.154 | 2801 | 2.9 | — | — |
| Minibatch k-means | 8 | 0.107 | 0.041 | 0.140 | 2748 | 6.8 | — | — |
| Minibatch k-means | 16 | 0.115 | 0.051 | 0.172 | 585 | 12.9 | — | 0.484 |
| Minibatch k-means | 32 | 0.130 | 0.046 | 0.179 | 562 | 27.9 | — | — |
| Minibatch k-means | 64 | 0.145 | 0.044 | 0.199 | 135 | 53.1 | — | — |
| Minibatch k-means | 128 | 0.123 | 0.040 | 0.199 | 81 | 109.6 | — | — |
| Full k-means | 16 | 0.140 | 0.051 | 0.176 | 669 | 12.5 | — | 0.818 |
| Full k-means | 32 | 0.154 | 0.049 | 0.186 | 331 | 25.4 | — | — |
| Full k-means | 64 | 0.150 | 0.044 | 0.196 | 212 | 50.9 | — | — |

## Native English topic SVD 128

English speeches with at least 40 word tokens. New native word/bigram TF-IDF and 128-dimensional SVD, with a fixed procedural stop list, then L2 normalization. No translations or external models.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 8 | 0.019 | 0.199 | 0.075 | 1656 | 6.8 | -8660111 | — |
| Diagonal GMM | 16 | 0.025 | 0.184 | 0.063 | 744 | 13.5 | -8814499 | 0.548 |
| Diagonal GMM | 32 | 0.045 | 0.150 | 0.046 | 357 | 26.5 | -8983402 | — |
| Diagonal GMM | 64 | 0.051 | 0.128 | 0.051 | 151 | 54.1 | -9252553 | — |
| Full k-means | 8 | 0.030 | 0.332 | 0.078 | 3726 | 6.8 | — | — |
| Full k-means | 16 | 0.039 | 0.227 | 0.058 | 627 | 12.6 | — | 0.547 |
| Full k-means | 32 | 0.052 | 0.170 | 0.050 | 414 | 25.9 | — | — |
| Full k-means | 64 | 0.062 | 0.125 | 0.044 | 218 | 58.1 | — | — |

## Native French topic SVD 128

French speeches with at least 40 word tokens. New native word/bigram TF-IDF and 128-dimensional SVD, with a fixed procedural stop list, then L2 normalization. No translations or external models.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 8 | 0.012 | 0.038 | 0.015 | 2294 | 7.2 | -8303999 | — |
| Diagonal GMM | 16 | 0.020 | 0.036 | 0.014 | 477 | 12.7 | -8455123 | 0.420 |
| Diagonal GMM | 32 | 0.037 | 0.038 | 0.017 | 266 | 26.5 | -8631335 | — |
| Diagonal GMM | 64 | 0.064 | 0.032 | 0.017 | 211 | 57.2 | -8910876 | — |
| Full k-means | 8 | 0.024 | 0.045 | 0.016 | 1493 | 6.3 | — | — |
| Full k-means | 16 | 0.034 | 0.045 | 0.015 | 692 | 12.2 | — | 0.415 |
| Full k-means | 32 | 0.053 | 0.039 | 0.016 | 291 | 25.5 | — | — |
| Full k-means | 64 | 0.077 | 0.035 | 0.018 | 122 | 56.8 | — | — |

## Cached English word SVD 64

Rebuilt word TF-IDF/SVD, L2 normalized. French uses the existing translated-text cache. All distinct speeches.

| Method | k | Silhouette | Source AMI | Length AMI | Smallest cluster | Effective k | BIC | Seed ARI at k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diagonal GMM | 4 | 0.037 | 0.234 | 0.152 | 33012 | 3.9 | -3975559 | — |
| Diagonal GMM | 8 | 0.045 | 0.361 | 0.175 | 8423 | 7.5 | -4254655 | — |
| Diagonal GMM | 16 | 0.053 | 0.316 | 0.179 | 2607 | 14.2 | -4557071 | 0.515 |
| Diagonal GMM | 32 | 0.067 | 0.321 | 0.197 | 505 | 27.9 | -4810127 | — |
| Diagonal GMM | 64 | 0.090 | 0.296 | 0.197 | 378 | 49.7 | -5126076 | — |
| Full covariance GMM | 8 | 0.032 | 0.290 | 0.095 | 11933 | 7.2 | -6049158 | — |
| Full covariance GMM | 16 | 0.012 | 0.313 | 0.115 | 4243 | 14.1 | -6417852 | — |
| Minibatch k-means | 4 | 0.098 | 0.135 | 0.169 | 14719 | 3.3 | — | — |
| Minibatch k-means | 8 | 0.069 | 0.311 | 0.146 | 6468 | 6.9 | — | — |
| Minibatch k-means | 16 | 0.103 | 0.299 | 0.151 | 1314 | 12.2 | — | 0.567 |
| Minibatch k-means | 32 | 0.113 | 0.306 | 0.162 | 969 | 26.5 | — | — |
| Minibatch k-means | 64 | 0.124 | 0.286 | 0.177 | 456 | 51.4 | — | — |
| Minibatch k-means | 128 | 0.113 | 0.260 | 0.189 | 143 | 104.0 | — | — |
| Full k-means | 16 | 0.112 | 0.305 | 0.156 | 1220 | 13.2 | — | 0.652 |
| Full k-means | 32 | 0.136 | 0.298 | 0.164 | 489 | 24.6 | — | — |
| Full k-means | 64 | 0.137 | 0.286 | 0.186 | 625 | 51.3 | — | — |

## Research readouts using proxy labels

Hard k-means memberships or GMM posterior probabilities feed a linear ridge. The 200 or 400 proxy training labels are the same five source-balanced draws as the previous study. No cluster was fitted on these targets. CCC is shown after OOF moment calibration fitted only on those labels; values are mean ± SD across draws. Raw CCC and all other statistics are in readout_results.csv. These are exploratory results on reused mock targets, not official validation.

### mock_test

| Readout | V at 200 | A at 200 | V at 400 | A at 400 |
| --- | --- | --- | --- | --- |
| all342_plus__all_pca32__gmm_diag__32 | 0.585 ± 0.012 | 0.820 ± 0.006 | 0.631 ± 0.007 | 0.845 ± 0.016 |
| all342_plus__native_paired__kmeans_full__64 | 0.577 ± 0.019 | 0.820 ± 0.010 | 0.622 ± 0.006 | 0.837 ± 0.014 |
| all342_plus__word64_cos__kmeans_full__64 | 0.577 ± 0.016 | 0.818 ± 0.012 | 0.623 ± 0.009 | 0.840 ± 0.017 |
| all_pca32__gmm_diag__16 | 0.370 ± 0.018 | 0.611 ± 0.015 | 0.396 ± 0.018 | 0.644 ± 0.007 |
| all_pca32__gmm_diag__32 | 0.408 ± 0.026 | 0.712 ± 0.019 | 0.441 ± 0.016 | 0.733 ± 0.011 |
| all_pca32__gmm_diag__64 | 0.396 ± 0.021 | 0.666 ± 0.024 | 0.453 ± 0.023 | 0.715 ± 0.021 |
| all_pca32__gmm_full__16 | 0.344 ± 0.046 | 0.707 ± 0.021 | 0.368 ± 0.017 | 0.729 ± 0.007 |
| all_pca32__kmeans__16 | 0.269 ± 0.032 | 0.735 ± 0.015 | 0.305 ± 0.007 | 0.750 ± 0.003 |
| all_pca32__kmeans__32 | 0.441 ± 0.032 | 0.742 ± 0.023 | 0.462 ± 0.031 | 0.758 ± 0.019 |
| all_pca32__kmeans__64 | 0.405 ± 0.037 | 0.694 ± 0.030 | 0.468 ± 0.041 | 0.742 ± 0.020 |
| all_pca32__kmeans_full__32 | 0.413 ± 0.024 | 0.733 ± 0.022 | 0.452 ± 0.024 | 0.758 ± 0.011 |
| glove50_cos__gmm_diag__16 | 0.266 ± 0.052 | 0.630 ± 0.008 | 0.324 ± 0.023 | 0.652 ± 0.005 |
| glove50_cos__gmm_diag__32 | 0.254 ± 0.128 | 0.615 ± 0.027 | 0.346 ± 0.033 | 0.655 ± 0.010 |
| glove50_cos__gmm_diag__64 | 0.289 ± 0.058 | 0.606 ± 0.037 | 0.351 ± 0.024 | 0.666 ± 0.021 |
| glove50_cos__gmm_full__16 | 0.186 ± 0.093 | 0.623 ± 0.031 | 0.229 ± 0.016 | 0.641 ± 0.002 |
| glove50_cos__kmeans__16 | 0.194 ± 0.105 | 0.612 ± 0.021 | 0.250 ± 0.042 | 0.642 ± 0.009 |
| glove50_cos__kmeans__32 | 0.259 ± 0.066 | 0.637 ± 0.060 | 0.317 ± 0.035 | 0.671 ± 0.008 |
| glove50_cos__kmeans__64 | 0.240 ± 0.049 | 0.565 ± 0.046 | 0.320 ± 0.028 | 0.641 ± 0.016 |
| glove50_cos__kmeans_full__32 | 0.234 ± 0.117 | 0.625 ± 0.056 | 0.356 ± 0.024 | 0.671 ± 0.013 |
| native_barlow32_z__gmm_diag__16 | 0.411 ± 0.039 | 0.523 ± 0.020 | 0.437 ± 0.011 | 0.555 ± 0.015 |
| native_barlow32_z__gmm_diag__32 | 0.470 ± 0.033 | 0.660 ± 0.008 | 0.501 ± 0.008 | 0.689 ± 0.022 |
| native_barlow32_z__gmm_diag__64 | 0.489 ± 0.034 | 0.696 ± 0.024 | 0.542 ± 0.017 | 0.751 ± 0.026 |
| native_barlow32_z__kmeans__16 | 0.141 ± 0.017 | 0.521 ± 0.020 | 0.160 ± 0.021 | 0.540 ± 0.008 |
| native_barlow32_z__kmeans__32 | 0.473 ± 0.010 | 0.697 ± 0.022 | 0.501 ± 0.012 | 0.732 ± 0.013 |
| native_barlow32_z__kmeans__64 | 0.467 ± 0.039 | 0.679 ± 0.015 | 0.506 ± 0.022 | 0.740 ± 0.019 |
| native_paired__gmm_diag__16 | 0.327 ± 0.029 | 0.651 ± 0.030 | 0.338 ± 0.018 | 0.680 ± 0.013 |
| native_paired__gmm_diag__32 | 0.318 ± 0.060 | 0.619 ± 0.039 | 0.342 ± 0.018 | 0.689 ± 0.014 |
| native_paired__gmm_diag__64 | 0.312 ± 0.056 | 0.569 ± 0.030 | 0.345 ± 0.020 | 0.660 ± 0.019 |
| native_paired__kmeans__16 | 0.354 ± 0.025 | 0.645 ± 0.028 | 0.399 ± 0.011 | 0.678 ± 0.011 |
| native_paired__kmeans__32 | 0.283 ± 0.041 | 0.597 ± 0.032 | 0.309 ± 0.021 | 0.663 ± 0.021 |
| native_paired__kmeans__64 | 0.268 ± 0.032 | 0.543 ± 0.034 | 0.298 ± 0.038 | 0.631 ± 0.019 |
| native_paired__kmeans_full__16 | 0.326 ± 0.031 | 0.631 ± 0.019 | 0.343 ± 0.020 | 0.658 ± 0.011 |
| native_paired__kmeans_full__32 | 0.303 ± 0.026 | 0.566 ± 0.025 | 0.348 ± 0.019 | 0.649 ± 0.016 |
| native_paired__kmeans_full__64 | 0.283 ± 0.041 | 0.565 ± 0.031 | 0.327 ± 0.029 | 0.644 ± 0.016 |
| word64_cos__gmm_diag__16 | 0.301 ± 0.049 | 0.612 ± 0.011 | 0.324 ± 0.022 | 0.633 ± 0.011 |
| word64_cos__gmm_diag__32 | 0.323 ± 0.034 | 0.596 ± 0.031 | 0.371 ± 0.021 | 0.636 ± 0.011 |
| word64_cos__gmm_diag__64 | 0.287 ± 0.025 | 0.569 ± 0.018 | 0.352 ± 0.023 | 0.632 ± 0.014 |
| word64_cos__gmm_full__16 | 0.174 ± 0.033 | 0.565 ± 0.024 | 0.205 ± 0.012 | 0.588 ± 0.005 |
| word64_cos__kmeans__16 | 0.292 ± 0.057 | 0.600 ± 0.026 | 0.345 ± 0.005 | 0.629 ± 0.010 |
| word64_cos__kmeans__32 | 0.329 ± 0.033 | 0.582 ± 0.037 | 0.378 ± 0.024 | 0.616 ± 0.003 |
| word64_cos__kmeans__64 | 0.307 ± 0.031 | 0.556 ± 0.034 | 0.367 ± 0.028 | 0.613 ± 0.019 |
| word64_cos__kmeans_full__16 | 0.300 ± 0.047 | 0.610 ± 0.027 | 0.334 ± 0.009 | 0.629 ± 0.002 |
| word64_cos__kmeans_full__32 | 0.297 ± 0.076 | 0.592 ± 0.029 | 0.342 ± 0.013 | 0.623 ± 0.008 |
| word64_cos__kmeans_full__64 | 0.328 ± 0.014 | 0.576 ± 0.047 | 0.380 ± 0.027 | 0.640 ± 0.015 |

### holdout5k

| Readout | V at 200 | A at 200 | V at 400 | A at 400 |
| --- | --- | --- | --- | --- |
| all342_plus__all_pca32__gmm_diag__32 | 0.587 ± 0.015 | 0.821 ± 0.007 | 0.634 ± 0.007 | 0.844 ± 0.011 |
| all342_plus__native_paired__kmeans_full__64 | 0.580 ± 0.019 | 0.817 ± 0.009 | 0.630 ± 0.006 | 0.835 ± 0.011 |
| all342_plus__word64_cos__kmeans_full__64 | 0.580 ± 0.017 | 0.817 ± 0.012 | 0.630 ± 0.005 | 0.841 ± 0.012 |
| all_pca32__gmm_diag__16 | 0.395 ± 0.021 | 0.640 ± 0.012 | 0.429 ± 0.010 | 0.667 ± 0.001 |
| all_pca32__gmm_diag__32 | 0.412 ± 0.018 | 0.724 ± 0.018 | 0.452 ± 0.012 | 0.739 ± 0.013 |
| all_pca32__gmm_diag__64 | 0.421 ± 0.028 | 0.674 ± 0.025 | 0.466 ± 0.009 | 0.722 ± 0.018 |
| all_pca32__gmm_full__16 | 0.357 ± 0.050 | 0.678 ± 0.017 | 0.409 ± 0.008 | 0.698 ± 0.002 |
| all_pca32__kmeans__16 | 0.296 ± 0.055 | 0.735 ± 0.009 | 0.348 ± 0.007 | 0.747 ± 0.003 |
| all_pca32__kmeans__32 | 0.438 ± 0.029 | 0.741 ± 0.013 | 0.472 ± 0.024 | 0.759 ± 0.017 |
| all_pca32__kmeans__64 | 0.407 ± 0.034 | 0.680 ± 0.024 | 0.475 ± 0.024 | 0.741 ± 0.016 |
| all_pca32__kmeans_full__32 | 0.427 ± 0.027 | 0.730 ± 0.017 | 0.475 ± 0.013 | 0.760 ± 0.014 |
| glove50_cos__gmm_diag__16 | 0.288 ± 0.041 | 0.630 ± 0.013 | 0.336 ± 0.024 | 0.655 ± 0.010 |
| glove50_cos__gmm_diag__32 | 0.254 ± 0.126 | 0.617 ± 0.015 | 0.339 ± 0.024 | 0.656 ± 0.017 |
| glove50_cos__gmm_diag__64 | 0.286 ± 0.036 | 0.591 ± 0.025 | 0.340 ± 0.023 | 0.651 ± 0.015 |
| glove50_cos__gmm_full__16 | 0.182 ± 0.093 | 0.626 ± 0.023 | 0.232 ± 0.018 | 0.642 ± 0.007 |
| glove50_cos__kmeans__16 | 0.216 ± 0.116 | 0.602 ± 0.020 | 0.282 ± 0.058 | 0.631 ± 0.012 |
| glove50_cos__kmeans__32 | 0.255 ± 0.047 | 0.613 ± 0.048 | 0.298 ± 0.022 | 0.645 ± 0.009 |
| glove50_cos__kmeans__64 | 0.245 ± 0.048 | 0.564 ± 0.037 | 0.317 ± 0.009 | 0.634 ± 0.018 |
| glove50_cos__kmeans_full__32 | 0.237 ± 0.121 | 0.615 ± 0.036 | 0.343 ± 0.014 | 0.656 ± 0.011 |
| native_barlow32_z__gmm_diag__16 | 0.408 ± 0.034 | 0.518 ± 0.019 | 0.433 ± 0.011 | 0.547 ± 0.018 |
| native_barlow32_z__gmm_diag__32 | 0.451 ± 0.033 | 0.678 ± 0.008 | 0.483 ± 0.018 | 0.702 ± 0.017 |
| native_barlow32_z__gmm_diag__64 | 0.500 ± 0.027 | 0.692 ± 0.032 | 0.539 ± 0.021 | 0.740 ± 0.022 |
| native_barlow32_z__kmeans__16 | 0.147 ± 0.036 | 0.486 ± 0.013 | 0.166 ± 0.032 | 0.495 ± 0.010 |
| native_barlow32_z__kmeans__32 | 0.457 ± 0.022 | 0.683 ± 0.013 | 0.486 ± 0.014 | 0.715 ± 0.015 |
| native_barlow32_z__kmeans__64 | 0.477 ± 0.027 | 0.679 ± 0.013 | 0.514 ± 0.012 | 0.736 ± 0.018 |
| native_paired__gmm_diag__16 | 0.365 ± 0.014 | 0.623 ± 0.034 | 0.381 ± 0.011 | 0.651 ± 0.014 |
| native_paired__gmm_diag__32 | 0.352 ± 0.040 | 0.599 ± 0.033 | 0.372 ± 0.008 | 0.665 ± 0.015 |
| native_paired__gmm_diag__64 | 0.330 ± 0.026 | 0.543 ± 0.034 | 0.368 ± 0.023 | 0.640 ± 0.018 |
| native_paired__kmeans__16 | 0.374 ± 0.022 | 0.620 ± 0.038 | 0.408 ± 0.012 | 0.659 ± 0.009 |
| native_paired__kmeans__32 | 0.325 ± 0.023 | 0.582 ± 0.038 | 0.355 ± 0.023 | 0.648 ± 0.018 |
| native_paired__kmeans__64 | 0.292 ± 0.021 | 0.531 ± 0.040 | 0.325 ± 0.044 | 0.621 ± 0.014 |
| native_paired__kmeans_full__16 | 0.350 ± 0.023 | 0.614 ± 0.021 | 0.368 ± 0.012 | 0.639 ± 0.010 |
| native_paired__kmeans_full__32 | 0.333 ± 0.008 | 0.556 ± 0.026 | 0.370 ± 0.017 | 0.641 ± 0.012 |
| native_paired__kmeans_full__64 | 0.307 ± 0.034 | 0.542 ± 0.031 | 0.360 ± 0.021 | 0.627 ± 0.015 |
| word64_cos__gmm_diag__16 | 0.361 ± 0.049 | 0.609 ± 0.009 | 0.396 ± 0.011 | 0.628 ± 0.007 |
| word64_cos__gmm_diag__32 | 0.354 ± 0.034 | 0.593 ± 0.037 | 0.402 ± 0.022 | 0.633 ± 0.012 |
| word64_cos__gmm_diag__64 | 0.324 ± 0.029 | 0.563 ± 0.021 | 0.395 ± 0.016 | 0.634 ± 0.019 |
| word64_cos__gmm_full__16 | 0.166 ± 0.050 | 0.542 ± 0.028 | 0.214 ± 0.015 | 0.576 ± 0.002 |
| word64_cos__kmeans__16 | 0.322 ± 0.052 | 0.614 ± 0.027 | 0.381 ± 0.009 | 0.644 ± 0.009 |
| word64_cos__kmeans__32 | 0.351 ± 0.035 | 0.601 ± 0.031 | 0.406 ± 0.018 | 0.633 ± 0.011 |
| word64_cos__kmeans__64 | 0.336 ± 0.037 | 0.569 ± 0.033 | 0.395 ± 0.018 | 0.621 ± 0.017 |
| word64_cos__kmeans_full__16 | 0.336 ± 0.056 | 0.616 ± 0.028 | 0.378 ± 0.006 | 0.638 ± 0.005 |
| word64_cos__kmeans_full__32 | 0.321 ± 0.069 | 0.604 ± 0.031 | 0.377 ± 0.014 | 0.634 ± 0.009 |
| word64_cos__kmeans_full__64 | 0.341 ± 0.018 | 0.570 ± 0.040 | 0.407 ± 0.020 | 0.641 ± 0.007 |
