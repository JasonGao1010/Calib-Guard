# Stage 4d Operational Examples Log

Revision date: 2026-06-26, Asia/Shanghai

Status: **completed for current draft**

Generated/updated by: `scripts/make_cvpr_figures.py`

## Purpose

This pass adds qualitative and operational examples to the manuscript so the paper does not rely only on tables and aggregate plots. The new figure separates what the controller can see before writeback from what is known only during offline evaluation.

## Added Manuscript Content

- Added `Operational Examples` under `Main Results`.
- Added `figures/operational_examples.pdf` and `figures/operational_examples.png`.
- Updated `main.tex` to include the new double-column figure.
- Revised the limitations paragraph so it no longer says the figures still need redesign.

## Figure Evidence

The figure uses existing real-scene visualizations under:

- `outputs/visualizations/readme_stage_real_scene_examples/stage_02_candidate_extrinsic/00_current_vs_candidate_projection.png`
- `outputs/visualizations/readme_stage_real_scene_examples/stage_07_semantic_regions/00_semantic_class_and_group_overlay.png`
- `outputs/visualizations/readme_stage_real_scene_examples/stage_08_temporal_window/00_prev_current_following_real_frames.png`
- `outputs/visualizations/readme_stage_real_scene_examples/stage_05_effect_labels/00_r0_effect_label_examples.png`

The original report titles are cropped out. The manuscript figure uses paper-facing labels only.

## Claim Boundary

The qualitative examples are illustrative. They do not add new accept rows, do not change the 332/0/0 result, and do not prove cross-source or cross-detector generalization. The bottom row uses offline labels only to illustrate the evaluation protocol; it is not method input.
