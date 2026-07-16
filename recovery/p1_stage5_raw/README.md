# P1 Stage5 Raw-Trail Recovery

Recovered on 2026-07-16 from unreachable Git blobs before garbage collection. The large JSONL files are intentionally ignored by Git; this README and the rebuilt report are the durable index.

## Recovered files

| Local file | Git blob | Rows | SHA-256 | Role |
|---|---|---:|---|---|
| `nuscenes_bevfusion_metric_harm_10sweep.legacy_complete.jsonl` | `d95652f7fcec4de6552f80be1b90013937ecfbe0` | 68,298 | `b2beebeea8b2211333bf6aba18a63e97608fb18aeb4036c015e234e7b98c7152` | Complete legacy downstream metric trail at four distance thresholds. |
| `nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl` | `eec13c9727fa8c6fddf993de38fc5c9354be52b9` | 68,298 | `d82f49ffaa543e2d8d0dbf9e807675fda4a9b88b4eedb33bafc8ef75b19af719` | Matching candidate/sample/projection/split manifest. |
| `stage5_risk_optimal_effect_labels.rebuilt.jsonl` | regenerated | 68,298 | `26579132bdb4db2fa996a5f40a8b4ebf6fe3df147f88e132f63c7dc0dfb6e310` | Stage5 labels rebuilt in isolation; never used as a pre-writeback feature. |
| `stage5_risk_optimal_effect_labels_report.rebuilt.json` | regenerated | report | `ae1919d4876fefaed3fc3166a2b0bacd113e2d622c4050546a12913a7850c45f` | Machine-readable reconstruction summary. |

## Verification result

- Rebuilt primary R0 labels: 5,229 beneficial / 4,334 harmful / 58,735 no-risk.
- Raw legacy split counts: test 13,580 / train 41,116 / val 13,602.
- Candidate IDs overlap the surviving Stage23B BEVCalib rows exactly: 68,298 / 68,298.
- Rebuilt versus Stage23B BEVCalib labels: 0 mismatches.
- The helper was run only against the isolated recovery paths and did not overwrite canonical outputs.
- An external compressed mirror is stored at `/mnt/e/CalibGuard_recovery/p1_stage5_raw_20260716.tar.zst`; archive SHA-256 is `0786a58d2f6f1011b3f03b25a91ac6950eeca607ca1c9943acb4838c0a2bb709`.

## Rebuild command

```bash
python scripts/build_stage5_risk_optimal_effect_labels.py \
  --results recovery/p1_stage5_raw/nuscenes_bevfusion_metric_harm_10sweep.legacy_complete.jsonl \
  --output recovery/p1_stage5_raw/stage5_risk_optimal_effect_labels.rebuilt.jsonl \
  --report recovery/p1_stage5_raw/stage5_risk_optimal_effect_labels_report.rebuilt.json
```

## Scientific boundary

This recovery restores a primary downstream metric/label trail for the 68,298 BEVCalib candidate rows. It does not restore the candidate transform cache, `T_base/T_prop`, the frozen-policy table, Stage10.19 lock/hash, or the Stage9/10 development-visible scene lists. Therefore it strengthens effect-label provenance but does not turn 332/0/0 into an untouched or scene-disjoint confirmation result.
