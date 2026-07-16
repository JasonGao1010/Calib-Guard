# AAAI-P1 Evidence Recovery Report

Generated: 2026-07-16T05:11:52.479621+00:00.

## Decision

An isolated legacy-complete Stage5 raw trail now rebuilds all 68,298 BEVCalib effect labels with zero mismatch against Stage23B. The frozen policy table, pose matrices, Stage10.19 lock/hash, and historical development exposure remain missing. P1 is therefore stronger at the effect-label layer but still blocked for confirmatory wording.

## Reconstructed aggregates

- BEVCalib direct writeback: 5229 beneficial / 4334 harmful / 58735 no-risk.
- Reconstructed frozen accept: 332 beneficial / 0 harmful / 0 no-risk across 332 rows.
- Accepted rows span 193 scenes; the largest scene contributes 10 rows (3.01%).
- Candidate-level 0/332 one-sided 95% upper bound: 0.8983%; scene-event 0/193 bound: 1.5402%.
- 10,000 observed-scene bootstrap replicates keep zero observed contamination; accepted-row 95% range is 300–367. This does not estimate unseen contamination.
- I2PNet rank0 direct writeback: 2521 beneficial / 3848 harmful / 27780 no-risk.
- I2PNet frozen 186/0/0 cannot be reconstructed from the surviving table because the Stage18I accepted bucket is absent.
- Recovered Stage5 effect trail ready: True; candidate overlap 68298; label mismatches 0.

## Primary evidence status

- `stage10_19_primary_lock`: blocked; missing inputs=7, missing outputs=4.
- `stage18i_primary_transfer`: blocked; missing inputs=4, missing outputs=5.
- `stage24b2_diagnostic`: blocked; missing inputs=5, missing outputs=6.

## Provenance boundary

The scene splits in the surviving table were created for later diagnostics. They are useful for post-hoc concentration checks but do not establish which scenes were visible during Stage9/10 rule design. Until historical candidate/sample/scene lists are restored, all 68,298 BEVCalib rows remain unresolved with respect to the development-visible versus scene-disjoint confirmation classification.

## Paper use

The recovered raw trail makes the BEVCalib downstream effect labels directly auditable, while 332/0/0 remains a retrospective controller composition reconstructed from the later Stage23B table. It is not a replacement for Stage10.19 and cannot support an untouched or scene-disjoint confirmation claim. Stage24-A/B remain retrospective diagnostic evidence; Stage24-B2 and I2PNet 186/0/0 remain excluded until their primary artifacts are restored.
