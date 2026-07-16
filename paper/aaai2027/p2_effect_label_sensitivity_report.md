# AAAI P2 Effect-Label Sensitivity Audit

## Verdict

The primary R0 label is not a floating-point sign artifact: every non-zero R0 change corresponds to an integer change in the matched-GT count proxy. However, the magnitude and risk-definition audits show that the retrospective 332-row controller composition is specific to the chosen R0 task proxy and cannot be presented as metric-independent utility.

## Minimum-effect sensitivity of the 332 accepted rows

| minimum normalized improvement | beneficial | harmful | neutral |
|---:|---:|---:|---:|
| 0.0000 | 332 | 0 | 0 |
| 0.0025 | 332 | 0 | 0 |
| 0.0050 | 296 | 0 | 36 |
| 0.0100 | 138 | 0 | 194 |
| 0.0200 | 36 | 0 | 296 |

Effects exactly equal to a positive threshold count as meeting that threshold.

## Accepted-set sensitivity across risk definitions

| risk view | beneficial | harmful | neutral |
|---|---:|---:|---:|
| R0_nuscenes_match_uniform | 332 | 0 | 0 |
| R1_nuscenes_nds_recall_quality_proxy | 332 | 0 | 0 |
| R2_strict_localization | 326 | 4 | 2 |
| R3_vru_safety | 332 | 0 | 0 |
| R4_precision_pressure | 331 | 0 | 1 |
| R5_confidence_quality | 225 | 107 | 0 |

## Paper boundary

- R0 is a detector-specific missed-GT proxy, not official nuScenes mAP or NDS.
- R1--R5 are sensitivity views, not alternative ground truths.
- No repeated-inference noise floor is available, so positive margins are robustness analyses rather than calibrated significance thresholds.
- The 332 rows remain a retrospective R0 case composition; they are not a general calibration-utility guarantee.
