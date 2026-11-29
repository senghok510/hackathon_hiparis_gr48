# All results with supplied target moments

Every prediction vector is calibrated globally on the 3,611-row evaluation subset to V mean/SD = 0.485/0.081 and A = 0.518/0.079, then scored against the supplied rescaled target file. Values below are means ± SD across five label draws. The final outputs satisfy [0,1] and the specified moments after any clipping.

| Method | 200 V | 200 A | 400 V | 400 A |
| --- | --- | --- | --- | --- |
| ae16 | 0.389 ± 0.017 | 0.805 ± 0.012 | 0.411 ± 0.012 | 0.812 ± 0.006 |
| ae32 | 0.451 ± 0.025 | 0.799 ± 0.017 | 0.485 ± 0.013 | 0.818 ± 0.006 |
| ae64 | 0.488 ± 0.020 | 0.810 ± 0.012 | 0.532 ± 0.015 | 0.829 ± 0.005 |
| all342 | 0.573 ± 0.014 | 0.819 ± 0.007 | 0.617 ± 0.009 | 0.842 ± 0.015 |
| all342_plus_barlow32 | 0.593 ± 0.014 | 0.822 ± 0.007 | 0.643 ± 0.010 | 0.845 ± 0.015 |
| all342_plus_kmeans32 | 0.572 ± 0.013 | 0.822 ± 0.008 | 0.619 ± 0.008 | 0.845 ± 0.015 |
| all342_plus_native_aux | 0.594 ± 0.015 | 0.822 ± 0.007 | 0.631 ± 0.006 | 0.846 ± 0.014 |
| all342_plus_native_aux_barlow32 | 0.608 ± 0.015 | 0.825 ± 0.008 | 0.655 ± 0.007 | 0.848 ± 0.015 |
| barlow32 | 0.588 ± 0.024 | 0.775 ± 0.021 | 0.614 ± 0.015 | 0.794 ± 0.025 |
| cca32_both_views | 0.537 ± 0.012 | 0.783 ± 0.007 | 0.548 ± 0.008 | 0.793 ± 0.011 |
| cca32_semantic_view | 0.538 ± 0.010 | 0.737 ± 0.019 | 0.552 ± 0.017 | 0.769 ± 0.010 |
| dae16 | 0.396 ± 0.010 | 0.813 ± 0.012 | 0.401 ± 0.006 | 0.825 ± 0.009 |
| dae32 | 0.494 ± 0.009 | 0.800 ± 0.007 | 0.506 ± 0.010 | 0.809 ± 0.008 |
| existing_v2_scores2 | 0.589 ± 0.002 | 0.757 ± 0.002 | 0.592 ± 0.001 | 0.757 ± 0.002 |
| family_transformer32 | 0.490 ± 0.017 | 0.808 ± 0.011 | 0.508 ± 0.011 | 0.816 ± 0.008 |
| glove50 | 0.429 ± 0.009 | 0.690 ± 0.015 | 0.469 ± 0.014 | 0.711 ± 0.006 |
| glove_to_nrc_mlp_latent32 | 0.462 ± 0.014 | 0.699 ± 0.014 | 0.487 ± 0.013 | 0.698 ± 0.023 |
| glove_to_nrc_mlp_targets | 0.455 ± 0.027 | 0.677 ± 0.029 | 0.481 ± 0.015 | 0.694 ± 0.025 |
| glove_to_nrc_ridge_targets | 0.430 ± 0.018 | 0.669 ± 0.036 | 0.457 ± 0.008 | 0.698 ± 0.012 |
| group_dae32 | 0.498 ± 0.020 | 0.796 ± 0.013 | 0.527 ± 0.010 | 0.815 ± 0.008 |
| kmeans_distance32 | 0.577 ± 0.032 | 0.815 ± 0.003 | 0.621 ± 0.017 | 0.828 ± 0.005 |
| kmeans_rbf32 | 0.565 ± 0.025 | 0.794 ± 0.013 | 0.603 ± 0.016 | 0.801 ± 0.004 |
| native278_plus_native_aux | 0.574 ± 0.011 | 0.820 ± 0.004 | 0.622 ± 0.005 | 0.843 ± 0.012 |
| native278_plus_native_aux_barlow32 | 0.600 ± 0.010 | 0.824 ± 0.006 | 0.644 ± 0.012 | 0.848 ± 0.013 |
| native_auxiliary | 0.425 ± 0.026 | 0.702 ± 0.007 | 0.449 ± 0.009 | 0.716 ± 0.010 |
| native_barlow32 | 0.588 ± 0.020 | 0.787 ± 0.008 | 0.620 ± 0.018 | 0.806 ± 0.015 |
| native_kmeans32 | 0.605 ± 0.008 | 0.818 ± 0.010 | 0.630 ± 0.012 | 0.830 ± 0.005 |
| native_masked_token_transformer32 | 0.269 ± 0.042 | 0.616 ± 0.031 | 0.339 ± 0.026 | 0.657 ± 0.008 |
| native_pca32 | 0.525 ± 0.012 | 0.800 ± 0.010 | 0.556 ± 0.011 | 0.824 ± 0.008 |
| native_raw_dae32 | 0.490 ± 0.018 | 0.793 ± 0.005 | 0.515 ± 0.007 | 0.807 ± 0.007 |
| native_svd64 | 0.421 ± 0.026 | 0.681 ± 0.031 | 0.453 ± 0.021 | 0.729 ± 0.014 |
| native_token_cnn32 | 0.433 ± 0.012 | 0.730 ± 0.011 | 0.458 ± 0.008 | 0.744 ± 0.004 |
| native_token_cnn_targets | 0.435 ± 0.016 | 0.720 ± 0.012 | 0.462 ± 0.010 | 0.743 ± 0.005 |
| native_token_deepsets32 | 0.448 ± 0.025 | 0.703 ± 0.011 | 0.468 ± 0.009 | 0.716 ± 0.004 |
| native_token_deepsets_targets | 0.439 ± 0.027 | 0.697 ± 0.004 | 0.460 ± 0.008 | 0.714 ± 0.005 |
| native_token_glove_mean | 0.287 ± 0.043 | 0.659 ± 0.023 | 0.327 ± 0.023 | 0.678 ± 0.013 |
| native_token_transformer32 | 0.491 ± 0.026 | 0.720 ± 0.016 | 0.505 ± 0.010 | 0.736 ± 0.009 |
| native_token_transformer_targets | 0.485 ± 0.025 | 0.717 ± 0.027 | 0.505 ± 0.009 | 0.735 ± 0.007 |
| nrc32 | 0.380 ± 0.009 | 0.522 ± 0.019 | 0.414 ± 0.015 | 0.536 ± 0.011 |
| pca16 | 0.525 ± 0.012 | 0.812 ± 0.009 | 0.534 ± 0.010 | 0.823 ± 0.008 |
| pca32 | 0.540 ± 0.013 | 0.813 ± 0.005 | 0.559 ± 0.013 | 0.831 ± 0.011 |
| pca64 | 0.535 ± 0.015 | 0.789 ± 0.028 | 0.580 ± 0.018 | 0.816 ± 0.020 |
| random_projection32 | 0.307 ± 0.015 | 0.624 ± 0.022 | 0.348 ± 0.024 | 0.655 ± 0.013 |
| raw214 | 0.528 ± 0.014 | 0.808 ± 0.003 | 0.579 ± 0.006 | 0.828 ± 0.011 |
| raw214_plus_barlow32 | 0.580 ± 0.016 | 0.818 ± 0.005 | 0.631 ± 0.009 | 0.838 ± 0.013 |
| raw214_plus_dae32 | 0.535 ± 0.014 | 0.816 ± 0.004 | 0.581 ± 0.005 | 0.835 ± 0.012 |
| raw214_plus_family_transformer32 | 0.535 ± 0.016 | 0.816 ± 0.004 | 0.581 ± 0.005 | 0.837 ± 0.011 |
| raw214_plus_group_dae32 | 0.537 ± 0.014 | 0.814 ± 0.005 | 0.584 ± 0.005 | 0.835 ± 0.011 |
| raw214_plus_native_barlow32 | 0.581 ± 0.005 | 0.817 ± 0.005 | 0.629 ± 0.010 | 0.837 ± 0.012 |
| raw214_plus_native_masked_token_transformer32 | 0.523 ± 0.017 | 0.802 ± 0.004 | 0.582 ± 0.011 | 0.824 ± 0.013 |
| raw214_plus_native_svd64 | 0.556 ± 0.011 | 0.817 ± 0.003 | 0.605 ± 0.009 | 0.841 ± 0.012 |
| raw214_plus_native_token_cnn32 | 0.540 ± 0.019 | 0.814 ± 0.006 | 0.580 ± 0.010 | 0.834 ± 0.010 |
| raw214_plus_native_token_transformer32 | 0.540 ± 0.020 | 0.810 ± 0.007 | 0.587 ± 0.005 | 0.829 ± 0.013 |
| raw214_plus_semantic_to_nrc_mlp_latent32 | 0.548 ± 0.015 | 0.814 ± 0.004 | 0.598 ± 0.006 | 0.834 ± 0.012 |
| semantic_to_context_mlp_latent32 | 0.495 ± 0.010 | 0.652 ± 0.012 | 0.510 ± 0.012 | 0.665 ± 0.023 |
| semantic_to_context_mlp_targets | 0.478 ± 0.019 | 0.641 ± 0.004 | 0.498 ± 0.007 | 0.658 ± 0.022 |
| semantic_to_context_ridge_targets | 0.512 ± 0.008 | 0.695 ± 0.016 | 0.518 ± 0.007 | 0.705 ± 0.009 |
| semantic_to_nrc_mlp_latent32 | 0.488 ± 0.026 | 0.626 ± 0.020 | 0.506 ± 0.018 | 0.638 ± 0.024 |
| semantic_to_nrc_mlp_targets | 0.473 ± 0.026 | 0.613 ± 0.022 | 0.500 ± 0.020 | 0.624 ± 0.017 |
| semantic_to_nrc_ridge_targets | 0.481 ± 0.024 | 0.668 ± 0.025 | 0.514 ± 0.018 | 0.688 ± 0.018 |
| semantic_to_punctuation_mlp_latent32 | 0.349 ± 0.045 | 0.691 ± 0.018 | 0.389 ± 0.019 | 0.728 ± 0.004 |
| semantic_to_punctuation_mlp_targets | 0.310 ± 0.027 | 0.533 ± 0.022 | 0.314 ± 0.005 | 0.549 ± 0.009 |
| semantic_to_punctuation_ridge_targets | 0.391 ± 0.008 | 0.509 ± 0.011 | 0.390 ± 0.008 | 0.518 ± 0.008 |
| source_length | 0.209 ± 0.021 | 0.395 ± 0.052 | 0.237 ± 0.009 | 0.455 ± 0.013 |
| svd128_cached_translation | 0.458 ± 0.028 | 0.721 ± 0.021 | 0.498 ± 0.032 | 0.743 ± 0.016 |
| vae32 | 0.486 ± 0.020 | 0.796 ± 0.012 | 0.503 ± 0.016 | 0.811 ± 0.010 |
| wordsvd_to_nrc_ridge_targets | 0.381 ± 0.049 | 0.683 ± 0.020 | 0.434 ± 0.006 | 0.702 ± 0.010 |

## All 23 direct predictors

| Direct predictor | Original V | Original A | Rescaled V | Rescaled A |
| --- | --- | --- | --- | --- |
| existing_v2_fixed_hedge | 0.552 | 0.479 | 0.574 | 0.743 |
| semantic_to_nrc_ridge_fixed_hedge | 0.378 | 0.219 | 0.384 | 0.298 |
| glove_to_nrc_ridge_fixed_hedge | 0.364 | 0.241 | 0.373 | 0.329 |
| semantic_to_nrc_ridge_raw_mean | 0.147 | 0.070 | 0.369 | 0.318 |
| semantic_nrcV_punctuationA_fixed_hedge | 0.362 | 0.236 | 0.367 | 0.362 |
| semantic_to_nrc_mlp_fixed_hedge | 0.362 | 0.219 | 0.367 | 0.297 |
| glove_to_nrc_ridge_raw_mean | 0.123 | 0.057 | 0.366 | 0.330 |
| provided_nrc_fixed_hedge | 0.349 | 0.185 | 0.356 | 0.257 |
| glove_to_nrc_mlp_fixed_hedge | 0.343 | 0.216 | 0.348 | 0.298 |
| native_token_transformer_fixed_hedge | 0.340 | 0.224 | 0.346 | 0.303 |
| native_token_transformer_punctuationA_fixed_hedge | 0.340 | 0.293 | 0.346 | 0.422 |
| native_token_cnn_fixed_hedge | 0.336 | 0.200 | 0.343 | 0.274 |
| native_token_cnn_punctuationA_fixed_hedge | 0.336 | 0.252 | 0.343 | 0.370 |
| native_token_deepsets_fixed_hedge | 0.335 | 0.216 | 0.342 | 0.296 |
| native_token_deepsets_punctuationA_fixed_hedge | 0.335 | 0.195 | 0.342 | 0.293 |
| native_token_cnn_raw_mean | 0.125 | 0.056 | 0.335 | 0.302 |
| semantic_to_nrc_mlp_raw_mean | 0.155 | 0.076 | 0.333 | 0.302 |
| provided_nrc_raw | 0.179 | 0.082 | 0.330 | 0.268 |
| native_token_deepsets_raw_mean | 0.113 | 0.053 | 0.329 | 0.307 |
| glove_to_nrc_mlp_raw_mean | 0.142 | 0.073 | 0.314 | 0.290 |
| native_token_transformer_raw_mean | 0.136 | 0.081 | 0.304 | 0.297 |
| wordsvd_to_nrc_ridge_fixed_hedge | 0.266 | 0.190 | 0.268 | 0.258 |
| wordsvd_to_nrc_ridge_raw_mean | 0.080 | 0.059 | 0.252 | 0.304 |

## Previous and new 400-label probe scores

| Method | Original V | Original A | Rescaled V | Rescaled A |
| --- | --- | --- | --- | --- |
| ae16 | 0.408 | 0.803 | 0.411 | 0.812 |
| ae32 | 0.482 | 0.812 | 0.485 | 0.818 |
| ae64 | 0.530 | 0.824 | 0.532 | 0.829 |
| all342 | 0.615 | 0.840 | 0.617 | 0.842 |
| all342_plus_barlow32 | 0.642 | 0.843 | 0.643 | 0.845 |
| all342_plus_kmeans32 | 0.617 | 0.843 | 0.619 | 0.845 |
| all342_plus_native_aux | 0.629 | 0.844 | 0.631 | 0.846 |
| all342_plus_native_aux_barlow32 | 0.653 | 0.846 | 0.655 | 0.848 |
| barlow32 | 0.613 | 0.791 | 0.614 | 0.794 |
| cca32_both_views | 0.546 | 0.789 | 0.548 | 0.793 |
| cca32_semantic_view | 0.549 | 0.766 | 0.552 | 0.769 |
| dae16 | 0.398 | 0.817 | 0.401 | 0.825 |
| dae32 | 0.504 | 0.804 | 0.506 | 0.809 |
| existing_v2_scores2 | 0.591 | 0.755 | 0.592 | 0.757 |
| family_transformer32 | 0.505 | 0.809 | 0.508 | 0.816 |
| glove50 | 0.467 | 0.706 | 0.469 | 0.711 |
| glove_to_nrc_mlp_latent32 | 0.486 | 0.691 | 0.487 | 0.698 |
| glove_to_nrc_mlp_targets | 0.481 | 0.687 | 0.481 | 0.694 |
| glove_to_nrc_ridge_targets | 0.456 | 0.691 | 0.457 | 0.698 |
| group_dae32 | 0.525 | 0.810 | 0.527 | 0.815 |
| kmeans_distance32 | 0.620 | 0.827 | 0.621 | 0.828 |
| kmeans_rbf32 | 0.603 | 0.799 | 0.603 | 0.801 |
| native278_plus_native_aux | 0.620 | 0.841 | 0.622 | 0.843 |
| native278_plus_native_aux_barlow32 | 0.642 | 0.846 | 0.644 | 0.848 |
| native_auxiliary | 0.448 | 0.709 | 0.449 | 0.716 |
| native_barlow32 | 0.619 | 0.804 | 0.620 | 0.806 |
| native_kmeans32 | 0.629 | 0.828 | 0.630 | 0.830 |
| native_masked_token_transformer32 | 0.337 | 0.649 | 0.339 | 0.657 |
| native_pca32 | 0.555 | 0.821 | 0.556 | 0.824 |
| native_raw_dae32 | 0.513 | 0.803 | 0.515 | 0.807 |
| native_svd64 | 0.451 | 0.719 | 0.453 | 0.729 |
| native_token_cnn32 | 0.457 | 0.734 | 0.458 | 0.744 |
| native_token_cnn_targets | 0.460 | 0.733 | 0.462 | 0.743 |
| native_token_deepsets32 | 0.467 | 0.707 | 0.468 | 0.716 |
| native_token_deepsets_targets | 0.458 | 0.705 | 0.460 | 0.714 |
| native_token_glove_mean | 0.326 | 0.671 | 0.327 | 0.678 |
| native_token_transformer32 | 0.505 | 0.730 | 0.505 | 0.736 |
| native_token_transformer_targets | 0.504 | 0.728 | 0.505 | 0.735 |
| nrc32 | 0.412 | 0.529 | 0.414 | 0.536 |
| pca16 | 0.532 | 0.820 | 0.534 | 0.823 |
| pca32 | 0.557 | 0.829 | 0.559 | 0.831 |
| pca64 | 0.577 | 0.813 | 0.580 | 0.816 |
| random_projection32 | 0.345 | 0.650 | 0.348 | 0.655 |
| raw214 | 0.577 | 0.826 | 0.579 | 0.828 |
| raw214_plus_barlow32 | 0.631 | 0.836 | 0.631 | 0.838 |
| raw214_plus_dae32 | 0.580 | 0.833 | 0.581 | 0.835 |
| raw214_plus_family_transformer32 | 0.579 | 0.834 | 0.581 | 0.837 |
| raw214_plus_group_dae32 | 0.582 | 0.833 | 0.584 | 0.835 |
| raw214_plus_native_barlow32 | 0.627 | 0.835 | 0.629 | 0.837 |
| raw214_plus_native_masked_token_transformer32 | 0.580 | 0.821 | 0.582 | 0.824 |
| raw214_plus_native_svd64 | 0.603 | 0.838 | 0.605 | 0.841 |
| raw214_plus_native_token_cnn32 | 0.577 | 0.831 | 0.580 | 0.834 |
| raw214_plus_native_token_transformer32 | 0.585 | 0.827 | 0.587 | 0.829 |
| raw214_plus_semantic_to_nrc_mlp_latent32 | 0.597 | 0.831 | 0.598 | 0.834 |
| semantic_to_context_mlp_latent32 | 0.509 | 0.661 | 0.510 | 0.665 |
| semantic_to_context_mlp_targets | 0.497 | 0.655 | 0.498 | 0.658 |
| semantic_to_context_ridge_targets | 0.516 | 0.697 | 0.518 | 0.705 |
| semantic_to_nrc_mlp_latent32 | 0.506 | 0.632 | 0.506 | 0.638 |
| semantic_to_nrc_mlp_targets | 0.499 | 0.618 | 0.500 | 0.624 |
| semantic_to_nrc_ridge_targets | 0.513 | 0.682 | 0.514 | 0.688 |
| semantic_to_punctuation_mlp_latent32 | 0.388 | 0.726 | 0.389 | 0.728 |
| semantic_to_punctuation_mlp_targets | 0.312 | 0.548 | 0.314 | 0.549 |
| semantic_to_punctuation_ridge_targets | 0.388 | 0.515 | 0.390 | 0.518 |
| source_length | 0.237 | 0.448 | 0.237 | 0.455 |
| svd128_cached_translation | 0.496 | 0.740 | 0.498 | 0.743 |
| vae32 | 0.501 | 0.805 | 0.503 | 0.811 |
| wordsvd_to_nrc_ridge_targets | 0.432 | 0.693 | 0.434 | 0.702 |

[Per-draw, per-source metrics and all calibration variants](results.csv). [Complete aggregated metrics](summary.csv).
