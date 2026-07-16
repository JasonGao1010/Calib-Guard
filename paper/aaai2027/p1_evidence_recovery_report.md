# AAAI-P1 Evidence Recovery Report

Generated: 2026-07-16T04:34:56.776594+00:00.

## Decision

The surviving Stage23B table independently reconstructs the aggregate BEVCalib direct-writeback and frozen-accept counts, but it does not recreate the missing primary lock, pose matrices, or original hashes. P1 is therefore partially recovered and still blocked for confirmatory wording.

## Reconstructed aggregates

- BEVCalib direct writeback: 5229 beneficial / 4334 harmful / 58735 no-risk.
- Reconstructed frozen accept: 332 beneficial / 0 harmful / 0 no-risk across 332 rows.
- Accepted rows span 193 scenes; the largest scene contributes 10 rows (3.01%).
- Candidate-level 0/332 one-sided 95% upper bound: 0.8983%; scene-event 0/193 bound: 1.5402%.
- 10,000 observed-scene bootstrap replicates keep zero observed contamination; accepted-row 95% range is 300–367. This does not estimate unseen contamination.
- I2PNet rank0 direct writeback: 2521 beneficial / 3848 harmful / 27780 no-risk.
- I2PNet frozen 186/0/0 cannot be reconstructed from the surviving table because the Stage18I accepted bucket is absent.

## Primary evidence status

- `stage10_19_primary_lock`: blocked; missing inputs=7, missing outputs=4.
- `stage18i_primary_transfer`: blocked; missing inputs=4, missing outputs=5.
- `stage24b2_diagnostic`: blocked; missing inputs=5, missing outputs=6.

## Provenance boundary

The scene splits in the surviving table were created for later diagnostics. They are useful for post-hoc concentration checks but do not establish which scenes were visible during Stage9/10 rule design. Until historical candidate/sample/scene lists are restored, all 68,298 BEVCalib rows remain unresolved with respect to the development-visible versus scene-disjoint confirmation classification.

## Paper use

The reconstructed 332/0/0 may be cited only as secondary corroboration of the historical aggregate. It is not a replacement for Stage10.19 and cannot support an untouched or scene-disjoint confirmation claim. Stage24-A/B remain retrospective diagnostic evidence; Stage24-B2 and I2PNet 186/0/0 remain excluded until primary artifacts are restored.
