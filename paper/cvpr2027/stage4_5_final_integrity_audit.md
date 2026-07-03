# Stage 4.5 Final Integrity Audit

Verification date: 2026-06-26, Asia/Shanghai

Verification mode: ARS Stage 4.5 final-check

Verdict: PASS WITH NOTES

This audit checks the revised `main.tex` after Stage 4b-4d. It verifies reference existence, citation coverage, citation context, local numerical claims, internal consistency, originality spot checks, and paper-facing wording. Author-provided authorship, funding, conflict-of-interest, and data-release statements are recorded in the post-update section below; formal venue and legal checks remain outside this audit.

## Scope

- Manuscript: `paper/cvpr2027/main.tex`
- Bibliography: `paper/cvpr2027/references.bib`
- Figures: `paper/cvpr2027/figures/*.pdf`
- PDF: `paper/cvpr2027/main.pdf`
- Local evidence records:
  - `outputs/stage10_18_consolidated_paper_main_table.csv`
  - `outputs/stage10_17_full_baseline_ablation_table.csv`
  - `outputs/stage10_16_full_split_robustness_table.csv`
  - `outputs/stage12_5_statistical_reliability_report.json`
  - `outputs/stage10_15a_evidence_design_report.json`
  - `outputs/stage13_generalization_addendum.md`
  - `outputs/stage13_i2pnet_candidate_semantics_audit.md`
  - `outputs/stage13_second_downstream_bounded_attempt.md`
  - `outputs/stage15_ssl_baseline_preserving_extension_report.json`
  - `outputs/stage16_final_audit_report.json`
  - `outputs/stage16_2_freedom_identifiability_report.json`
  - `outputs/mathematical_claim_contract_audit.json`

## Verification Summary

| Category | Result | Notes |
| --- | --- | --- |
| Reference existence | PASS | 13/13 references verified against official or authoritative pages. |
| Bibliographic accuracy | PASS | Authors, title, venue, year, pages, DOI/URL checked where available. |
| Ghost citations | PASS | 13 cited keys, 13 bibliography entries, 0 dangling citations, 0 orphan references. |
| Citation context | PASS | All cited method/context claims match the cited source roles. |
| Statistical data | PASS | Main counts, ablations, splits, reliability bound, recovery pool, SSL, and Stage 16.2 numbers trace to saved records. |
| Internal consistency | PASS | The manuscript keeps the 332/0/0 main result and does not merge blocked side axes into the main claim. |
| Paper-facing wording | PASS | `main.tex` and figure text are free of scanned project-process terms. |
| Originality spot check | PASS WITH NOTES | Exact-phrase web checks did not find public matches for sampled CalibGuard-specific prose. This is not iThenticate/Turnitin. |
| Final package metadata | PASS WITH NOTES | Author contribution, funding, conflict, and data-release statements are now filled. Official CVPR template conversion remains a final-package item. |

## Reference Audit Trail

| Key | Verdict | Verification source | Confirmed information |
| --- | --- | --- | --- |
| `caesar2020nuscenes` | VERIFIED | https://openaccess.thecvf.com/content_CVPR_2020/html/Caesar_nuScenes_A_Multimodal_Dataset_for_Autonomous_Driving_CVPR_2020_paper.html | CVPR 2020 paper, title, authors, pages 11621-11631, nuScenes multimodal autonomous-driving dataset. |
| `yuan2025bevcalib` | VERIFIED | https://proceedings.mlr.press/v305/yuan25a.html | CoRL 2025 / PMLR 305 paper, title, authors, pages 4824-4836, BEVCalib geometry-guided BEV calibration framing. |
| `liu2022bevfusion` | VERIFIED | https://arxiv.org/abs/2205.13542 | BEVFusion title, authors, arXiv ID, ICRA 2023 note, BEV multi-sensor fusion framing. |
| `iyer2018calibnet` | VERIFIED | https://ieeexplore.ieee.org/document/8593693/ | IROS 2018 CalibNet paper, DOI 10.1109/IROS.2018.8593693, pages 1110-1117. |
| `lv2021lccnet` | VERIFIED | https://openaccess.thecvf.com/content/CVPR2021W/WAD/html/Lv_LCCNet_LiDAR_and_Camera_Self-Calibration_Using_Cost_Volume_Network_CVPRW_2021_paper.html | CVPRW 2021 LCCNet paper, authors, title, pages 2894-2901, cost-volume online self-calibration. |
| `bai2022transfusion` | VERIFIED | https://openaccess.thecvf.com/content/CVPR2022/papers/Bai_TransFusion_Robust_LiDAR-Camera_Fusion_for_3D_Object_Detection_With_Transformers_CVPR_2022_paper.pdf | CVPR 2022 TransFusion paper, LiDAR-camera fusion and robustness against image degradation / calibration error. |
| `openpcdet2020` | VERIFIED | https://github.com/open-mmlab/OpenPCDet | Official OpenPCDet repository and toolbox description for LiDAR-based 3D object detection. |
| `i2pnet2025github` | VERIFIED | https://github.com/IRMVLab/I2PNet | I2PNet TRO 2025 title, authors, pages 4643-4662, DOI 10.1109/TRO.2025.3588454. |
| `mv2d2023github` | VERIFIED | https://openaccess.thecvf.com/content/ICCV2023/html/Wang_Object_as_Query_Lifting_Any_2D_Object_Detector_to_3D_ICCV_2023_paper.html | ICCV 2023 MV2D paper, title, authors, pages 3791-3800. |
| `geifman2017selective` | VERIFIED | https://papers.neurips.cc/paper/7073-selective-classification-for-deep-neural-networks | NeurIPS 2017 selective-classification paper and risk/coverage abstention framing. |
| `geifman2019selectivenet` | VERIFIED | https://proceedings.mlr.press/v97/geifman19a.html | ICML 2019 / PMLR 97 SelectiveNet paper, authors, pages 2151-2159. |
| `angelopoulos2024conformal` | VERIFIED | https://openreview.net/forum?id=33XGfHLtZg | ICLR 2024 Conformal Risk Control paper, authors, risk-control framing. |
| `hendrycks2017baseline` | VERIFIED | https://openreview.net/forum?id=Hkg4TI9xl | ICLR 2017 OOD/error-detection baseline paper, authors and abstract. |

## Citation Context Results

| Manuscript context | Verdict | Rationale |
| --- | --- | --- |
| Learned and BEV-based LiDAR-camera calibration candidate generation. | VERIFIED | CalibNet, LCCNet, BEVCalib, and I2PNet are cited only as calibration/registration candidate-generation context, not as prior writeback controllers. |
| Downstream 3D perception evaluation. | VERIFIED | nuScenes, BEVFusion, OpenPCDet, and TransFusion are used as dataset/evaluator/context references. The manuscript does not claim TransFusion-Lidar proves camera-sensitive writeback generalization. |
| Selective update / risk-control lineage. | VERIFIED | Selective classification, SelectiveNet, conformal risk control, and OOD/error detection are cited as conceptual relatives for abstention/risk monitoring. The manuscript does not claim conformal guarantees. |
| MV2D as a possible second camera-sensitive evaluator. | VERIFIED | MV2D is cited only as an uncompleted camera-sensitive evaluation axis, not as completed evidence. |

## Local Claim Verification

| Claim | Evidence record | Verdict |
| --- | --- | --- |
| Full pool contains 68,298 candidates. | `outputs/stage10_18_consolidated_paper_main_table.csv`; `outputs/mathematical_claim_contract_audit.json` | VERIFIED |
| Direct writeback contains 5,229 beneficial / 4,334 harmful / 58,735 neutral candidates. | `outputs/stage10_18_consolidated_paper_main_table.csv`; `outputs/stage10_17_full_baseline_ablation_table.csv` | VERIFIED |
| Main rule accepts 332 beneficial / 0 harmful / 0 neutral candidates. | `outputs/stage10_18_consolidated_paper_main_table.csv`; `outputs/stage12_5_statistical_reliability_report.json` | VERIFIED |
| Accept set is 0.4861% of all candidates and 6.3492% of all beneficial candidates. | Recomputed from 332 / 68,298 and 332 / 5,229; also matches `outputs/stage10_16_full_split_robustness_table.csv` and `outputs/stage10_17_full_baseline_ablation_table.csv` | VERIFIED |
| Non-accept composition is 63,892 generic deferrals, 1,461 secondary-risk deferrals, 358 risk-conflict deferrals, 155 high-confidence quality candidates, 1,447 quality-like analysis candidates, and 653 flagged candidates. | `outputs/stage10_18_results_section_draft.md`; matched against current manuscript wording | VERIFIED |
| Component controls in Table 3 match full-pool ablations. | `outputs/stage10_17_full_baseline_ablation_table.csv`; `outputs/stage10_18_consolidated_paper_main_table.csv` | VERIFIED |
| Split stability counts day/night, rain/normal, scene folds, and magnitude splits remain observed-clean. | `outputs/stage10_16_full_split_robustness_table.csv`; `outputs/stage12_5_statistical_reliability_report.json` | VERIFIED |
| 95% upper contamination-rate bound is 0.008983 and upper count is 2.982. | `outputs/stage12_5_statistical_reliability_report.json` | VERIFIED |
| Recovery pool contains 43 beneficial / 35 harmful / 304 neutral; best reported subspaces are 7/0/13 and 2/0/13. | `outputs/stage10_15a_evidence_design_report.json`; `outputs/stage10_15a_candidate_subspace_scan.csv` | VERIFIED |
| SSL representation audit has 63,370 embedded candidates; first harmful rank is 50; best zero-harm/no-risk<=5 prefix contains one beneficial candidate. | `outputs/stage15_ssl_baseline_preserving_extension_report.json` | VERIFIED |
| Observable-manifold side route is not a strong expansion claim. | `outputs/stage16_final_audit_report.json` | VERIFIED |
| Learned score is largely explained by rule/utility projection: R2 0.9216, Spearman 0.9942, residual beneficial AUC 0.502, first harmful rank 2 in broad non-core/non-diagnostic set. | `outputs/stage16_2_freedom_identifiability_report.json` | VERIFIED |
| I2PNet has 6,019 candidate/effect-label entries but current candidate semantics block transfer interpretation. | `outputs/stage13_generalization_addendum.md`; `outputs/stage13_i2pnet_candidate_semantics_audit.md` | VERIFIED |
| Second camera-sensitive downstream validation is not ready; TransFusion-Lidar is not camera-sensitive writeback evidence in this workspace. | `outputs/stage13_second_downstream_bounded_attempt.md`; `state.md`; `artifact_index.md` | VERIFIED |

## Automated Checks

| Check | Command summary | Result |
| --- | --- | --- |
| Citation key coverage | Parsed `\\cite{}` keys and BibTeX entries. | 13 cited keys, 13 bibliography entries, 0 dangling, 0 orphan. |
| Manuscript process-term scan | Scanned `main.tex` for project-process terms such as Stage, workspace, cache, route, bucket, audit, placeholder, frozen, report, scorer. | 0 matches. |
| Figure text scan | Ran `pdftotext` over all figure PDFs and scanned the same term list. | 0 matches. |
| PDF text scan | Ran `pdftotext` on compiled PDF and scanned the same term list. | 0 matches. |
| Compile check | `latexmk -pdf -outdir=/tmp/calibguard_cvpr_stage45_build -interaction=nonstopmode main.tex` | Success, final `main.log` has no unresolved citation/reference warnings. |
| PDF placement check | `pdfinfo` on compiled PDF. | 8 pages, PDF 1.5, copied to `paper/cvpr2027/main.pdf`. |

## Originality Spot Check

Sampled exact-phrase searches:

- `"pre-writeback risk control" "CalibGuard"`
- `"The accepted subset has zero observed contamination"`
- `"The deferred set still contains beneficial candidates" "clean source of recall expansion"`
- `"Projection baseline explains the learned ordering" "residual score"`

No public exact match was found for the sampled CalibGuard-specific manuscript text. This is a lightweight web search screen only; it is not a substitute for professional plagiarism detection software.

## Issues and Notes

### SERIOUS

None found.

### MEDIUM

None found.

### MINOR / Final-Package Items

| Item | Location | Required action before formal submission |
| --- | --- | --- |
| Official venue formatting | Whole manuscript | Move from the current CVPR-style draft layout into the official target-year author kit once fixed by the conference. |
| Author contributions | `Author Contributions` section | Filled from author-provided information. |
| Funding and conflict statements | `Funding`, `Conflict of Interest` sections | Filled from author-provided information: no external funding and no competing interests. |
| Dataset and derived-record release | `Data Availability` section | Filled from author-provided information: no new dataset or derived candidate/effect-record release accompanies this manuscript. |
| License compatibility | Data/code release package | No release package is included in this draft. |
| External validation strategy | Main claim boundary | Decide whether to keep the paper as a bounded-controller manuscript or add a second camera-sensitive detector / clean candidate-source axis. |

## Final Judgment

The revised manuscript passes the factual integrity gate for the current bounded-controller claim. Deployment readiness, high-recall update, cross-source generalization, cross-detector generalization, and learned accept expansion are unsupported by the current evidence.

## Post-Re-Review Delta Verification

Update date: 2026-06-26, Asia/Shanghai

After Stage 3' re-review, `main.tex` was revised once more in Stage 4'. The delta added a boxed fixed decision procedure and a clearer fixed-rule / fixed-threshold sentence. No citation, numerical result, figure source, experiment, or claim boundary changed.

Delta checks:

| Check | Result |
| --- | --- |
| Recompiled PDF | Passed, 8 pages |
| Final LaTeX log unresolved citation/reference scan | Clean |
| Manuscript project-process term scan | 0 matches |
| Compiled PDF project-process term scan | Clean apart from normal algorithm wording |
| Factual impact | No new numerical or bibliographic claim added |

The Stage 4.5 verdict remains PASS WITH NOTES for the bounded-controller manuscript.

## Author-Provided Finalization Update

Update date: 2026-06-26, Asia/Shanghai

The manuscript now records Jinze Gao, Huazhong University of Science and Technology, as the author and affiliation. The author contribution, funding, conflict, and data-release statements have been filled in `main.tex`. No external funding, no competing interests, and no new dataset or derived candidate/effect-record release are declared for this draft.

Remaining finalization items:

| Item | Status |
| --- | --- |
| Official CVPR template conversion | Open |
| Optional second validation axis | Open research decision |
