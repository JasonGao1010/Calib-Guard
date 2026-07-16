# AAAI-27 Paper Configuration Record

Status: authorized by the user's end-to-end rewrite request; updated after P2.

| Field | Decision |
|---|---|
| Paper type | AAAI conference paper, critical empirical study |
| Primary field | Multimodal perception and sensor calibration |
| Secondary field | Selective decision making and empirical ML evaluation |
| Target venue | AAAI-27 Main Technical Track |
| Main language | English |
| Citation and format | Official AAAI-27 LaTeX style and bibliography style |
| Length | At most 7 pages of technical content; pages 8--9 references only |
| Review mode | Anonymous double-blind |
| Working title | Risk Is More Observable Than Utility in LiDAR--Camera Calibration Writeback |
| Main empirical unit | Candidate update row, paired within sample and clustered by scene |
| Main boundary | Offline, detector-specific, retrospective audit of a frozen historical representation |
| Excluded claims | Online closed-loop deployment, cross-detector generalization, metric-independent utility, conformal guarantee, true zero risk |

## Paper-facing evidence

- P1: recovered 68,298-row BEVCalib Stage5 effect trail.
- P2: R0 discreteness, minimum-effect margin, and R0--R5 utility sensitivity.
- P3/P3-v2: scene-grouped OOF risk--utility separability, pooled clustered ROC/AP, strata, sample-constrained ranking, tie handling, and retraining sensitivity.
- Historical controller: retrospective R0-specific case composition only.
- Oracle: offline candidate-bank headroom only.

## Writing constraint

The paper must lead with the empirical question and the negative/qualified
finding. Internal Stage names, legacy gate names, and workspace history are
supplementary provenance, not the main narrative.
