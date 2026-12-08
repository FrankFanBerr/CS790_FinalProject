# Evaluation provenance

- `results.md`: The Anh Tran's previously recorded evaluation, unchanged.
- `results_wenbo.md`: Wenbo Fan's updated local evaluation on the same 40 test ROIs, supplied December 4, 2026. A and B are unchanged; C was retrained after mask cleanup with 59 seed plus 116 accepted pool masks (175 training ROIs). The saved C settings are in `config_wenbo_C_corrected.json`.
- `archive/results_wenbo_before_mask_cleanup.md`: superseded Fan result with 179 training ROIs, retained for transparency. It is not an additional independent run.

Corrected C mean foreground Dice is 0.968 ± 0.011, with a minimum ROI Dice of 0.945. B remains highest in mean Dice (0.974). C's 0.001 minimum-score advantage over B is descriptive and does not establish superior robustness. Standard deviations describe variation across test ROIs, not training seeds.

The mask conversion fix removes stale outputs when labels are unusable. Local inspection confirmed 116 current pool masks. Historical configuration and exclusion handling for Tran's run remain unverified. The corrected C analysis followed inspection of the earlier test results and is reported as a corrective reanalysis, not a new untouched validation cohort.

Dataset images, derived image panels, checkpoints, and private raw data are not included in this update.
