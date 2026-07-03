# Stage 2.5 Pre-Review Integrity Audit

Verification date: 2026-06-26, Asia/Shanghai

Verdict: PASS WITH NOTES

This audit checks the current `main.tex` draft before CVPR-style review. It verifies that cited references exist, numerical claims trace to workspace artifacts, and the draft does not overstate the current CalibGuard evidence boundary. It is not a final submission audit.

## Scope

- Manuscript: `paper/cvpr2027/main.tex`
- Bibliography: `paper/cvpr2027/references.bib`
- Local evidence: `outputs/stage10_18_*`, `outputs/stage12_5_statistical_reliability_report.json`, `outputs/stage13_generalization_addendum.md`, `outputs/stage15_ssl_baseline_preserving_extension_report.json`, `outputs/stage16_final_audit_report.json`, `outputs/stage16_2_freedom_identifiability_report.json`, `outputs/mathematical_claim_contract_audit.json`
- Mode: ARS Stage 2.5 initial verification

## Summary

| Check | Result | Notes |
| --- | --- | --- |
| Reference existence | PASS | 8/8 entries verified against official or authoritative pages. |
| Ghost citations | PASS | All citation keys in `main.tex` are present in `references.bib`; no orphan reference remains. |
| Citation-context spot check | PASS | High-risk citation contexts were tightened where needed. |
| Statistical data | PASS after correction | The recovery-subspace sentence was corrected from an unsupported zero-no-risk wording to the audited 2/0/13 and 20+/0/<=5 boundary. |
| Internal consistency | PASS | Main 332/0/0, full-pool baselines, Stage 15, Stage 16, and Stage 16.2 boundaries match live artifacts. |
| Originality spot check | PASS WITH NOTES | Exact-phrase web spot checks did not find public text matches for sampled CalibGuard-specific sentences; this is not an iThenticate/Turnitin replacement. |
| AI research failure modes | PASS WITH NOTES | No blocking mode remains after the text corrections; final submission still needs artifact-release and license checks. |

## Reference Audit Trail

| Key | Verdict | Verification source | Confirmed information |
| --- | --- | --- | --- |
| `caesar2020nuscenes` | VERIFIED | CVF Open Access: https://openaccess.thecvf.com/content_CVPR_2020/html/Caesar_nuScenes_A_Multimodal_Dataset_for_Autonomous_Driving_CVPR_2020_paper.html | CVPR 2020 paper, authors, title, pages 11621-11631. |
| `yuan2025bevcalib` | VERIFIED | PMLR: https://proceedings.mlr.press/v305/yuan25a.html | CoRL 2025/PMLR entry, authors, title, pages 4824-4836. |
| `liu2022bevfusion` | VERIFIED | arXiv: https://arxiv.org/abs/2205.13542 | BEVFusion title, authors, arXiv ID, ICRA 2023 note. |
| `bai2022transfusion` | VERIFIED | CVF Open Access: https://openaccess.thecvf.com/content/CVPR2022/html/Bai_TransFusion_Robust_LiDAR-Camera_Fusion_for_3D_Object_Detection_With_Transformers_CVPR_2022_paper.html | CVPR 2022 paper, authors, title, pages 1090-1099. |
| `openpcdet2020` | VERIFIED | GitHub: https://github.com/open-mmlab/OpenPCDet | Official OpenPCDet citation and multi-modal nuScenes / BEVFusion support notes. |
| `i2pnet2025github` | VERIFIED | GitHub: https://github.com/IRMVLab/I2PNet | TRO 2025 title, authors, pages 4643-4662, DOI 10.1109/TRO.2025.3588454. |
| `mv2d2023github` | VERIFIED | CVF Open Access: https://openaccess.thecvf.com/content/ICCV2023/html/Wang_Object_as_Query_Lifting_Any_2D_Object_Detector_to_3D_ICCV_2023_paper.html | ICCV 2023 paper, authors, title, pages 3791-3800. |
| `geifman2017selective` | VERIFIED | NeurIPS proceedings: https://papers.neurips.cc/paper/7073-selective-classification-for-deep-neural-networks | NeurIPS 2017 paper, authors, title, selective-classification framing. |

## Claim Corrections Made

| Location | Issue | Fix |
| --- | --- | --- |
| Abstract and limitations | `safe subset` could be read as true safety guarantee. | Replaced with `observed-clean subset`. |
| Problem setting | `safe enough to write back` overstated the contract. | Replaced with `eligible for writeback under the conservative contract`. |
| Related work | I2PNet wording implied a camera-LiDAR online calibration extension not supported by the cited source. | Rewritten as an end-to-end 2D-3D image-to-point-cloud registration route for vehicle localization. |
| Related work | Selective prediction connection was uncited. | Added `geifman2017selective`. |
| Recovery-pool section | The sentence about zero-no-risk recovery subspace was not supported by `stage10_15a_candidate_subspace_scan.csv`. | Replaced with audited 7/0/13, 2/0/13, and 20+/0/<=5 scorer-entry boundary. |
| Stage 16.2 section | `top-2 contains a harmful row` was less precise than the audit report. | Rewritten as first harmful rank = 2. |

## Verified Local Claims

| Claim | Source artifact | Verdict |
| --- | --- | --- |
| Full pool has 68,298 candidates. | `outputs/stage10_18_consolidated_paper_main_table.csv` | VERIFIED |
| Direct writeback is 5,229 beneficial / 4,334 harmful / 58,735 no-risk. | `outputs/stage10_18_consolidated_paper_main_table.csv` | VERIFIED |
| Frozen policy accepts 332 beneficial / 0 harmful / 0 no-risk. | `outputs/stage10_18_consolidated_paper_main_table.csv`; `outputs/mathematical_claim_contract_audit.json` | VERIFIED |
| 95% upper contamination-rate bound is 0.008983, upper count 2.982. | `outputs/stage12_5_statistical_reliability_report.json` | VERIFIED |
| Split counts day/night, rain/normal, scene folds, magnitude splits remain observed-clean. | `outputs/stage10_18_results_section_draft.md`; `outputs/stage12_5_statistical_reliability_report.json` | VERIFIED |
| Recovery pool is 43 beneficial / 35 harmful / 304 no-risk. | `outputs/stage10_15a_evidence_design_report.json` | VERIFIED |
| Best current zero-harmful recovery subspace is 7 / 0 / 13 and no 20+/0/<=5 subspace exists. | `outputs/stage10_15a_evidence_design_report.json`; `outputs/stage10_15a_candidate_subspace_scan.csv` | VERIFIED |
| Stage 15 SSL audit has 63,370 embedding rows, first harmful rank 50, and max zero-harm/no-risk<=5 beneficial = 1. | `outputs/stage15_ssl_baseline_preserving_extension_report.json` | VERIFIED |
| Stage 16 diagnostic complement is not a strong expansion claim. | `outputs/stage16_final_audit_report.json` | VERIFIED |
| Stage 16.2 projection baseline explains learned score with R2 = 0.9216 and Spearman = 0.9942; residual beneficial AUC = 0.502. | `outputs/stage16_2_freedom_identifiability_report.json` | VERIFIED |
| I2PNet axis is blocked by current/candidate semantics and is not method-generalization failure. | `outputs/stage13_generalization_addendum.md` | VERIFIED |
| TransFusion-Lidar is not camera-sensitive writeback evidence in this workspace. | `state.md`; `artifact_index.md` | VERIFIED |

## Originality Spot Check

Sampled exact-phrase searches:

- `"pre-writeback risk control" "LiDAR-camera"`
- `"The current CalibGuard-Rule policy is deliberately conservative"`
- `"The best zero-harmful candidate subspace currently contains only 7 beneficial"`
- `"C_rule_projection_sufficient_statistic"`

No public exact text match was found for the sampled CalibGuard-specific prose. Some searches returned unrelated pages because individual words such as `conservative`, `risk`, or `subspace` are common. Treat this as a lightweight screen only.

## AI Research Failure Mode Checklist

| Mode | Status | Evidence |
| --- | --- | --- |
| Implementation bug passing self-review | CLEAR | Draft numbers trace to saved CSV/JSON/MD artifacts and readiness checks; no unsupported computed value remains after the recovery sentence fix. |
| Hallucinated citation | CLEAR | 8/8 references verified via official or authoritative pages. |
| Hallucinated experimental result | CLEAR | Main result, baselines, split counts, Stage 15, Stage 16, and Stage 16.2 numbers trace to saved workspace artifacts. |
| Shortcut reliance | CLEAR WITH NOTE | The draft does not claim learned generalization; split robustness and Stage 16.2 are framed as audits, not proof of deployment robustness. |
| Bug reframed as novel insight | CLEAR | Negative and blocked side-routes are written as boundaries, not surprising positive discoveries. |
| Methodology fabrication | CLEAR | Allowed/forbidden evidence and policy boundaries match `state.md`, `artifact_index.md`, and the mathematical contract audit. |
| Frame-lock at early stage | CLEAR WITH NOTE | The paper is now framed as high-precision pre-writeback risk control. Broad deployment and cross-source generalization are unsupported by current evidence. |

## Remaining Notes Before Stage 3 Review

- The manuscript still uses a simple `article` layout, not the official CVPR template.
- Figures are report-oriented placeholders and need CVPR-style redesign.
- Dataset license, cache release boundary, author contributions, funding, and conflict statements are not final.
- This Stage 2.5 audit supports moving to CVPR-style review, but Stage 4.5 must re-run a stricter final integrity check after revisions.
