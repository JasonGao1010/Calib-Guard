# Stage 4 Response to Reviewers Draft

Response date: 2026-06-26, Asia/Shanghai

Manuscript: `main.tex`

This response covers the first Stage 4 revision round after the internal CVPR-style review. It is a working response draft, not a final rebuttal letter.

## Response to Editor / Area Chair

### Comment EIC-1: The method is underspecified for CVPR.

**Response.** We agree. The revised manuscript adds a `Policy Materialization` subsection that explains the mutually exclusive pre-writeback buckets, allowed evidence, defer-first execution order, audit-only quality bucket, and frozen R0-safe accept bucket. The revision also states that the full-pool transfer used no rule search, no threshold expansion, and no label use during rule execution.

**Changes made.** Added a policy materialization table and execution-order paragraph in the Method section.

**Stage 4' update.** Added a boxed fixed decision procedure that lists inputs, outputs, evidence checks, positive support, risk vetoes, accept rule, and forbidden evidence.

**Status.** Resolved for the current bounded manuscript.

### Comment EIC-2: The contribution remains fragile without operational value or external validation.

**Response.** We agree. This revision keeps the claim bounded, adds an operational footprint paragraph to quantify how conservative the accept policy is, and adds real-frame operational examples separating pre-writeback evidence from offline labels. We do not claim cross-source or cross-detector success.

**Changes made.** Added accept rate, beneficial coverage, direct-writeback contamination, final non-accept composition, and an operational examples figure.

**Status.** Resolved for the current bounded manuscript. A second external validation axis would still strengthen the paper.

## Response to Reviewer 1: Methodology

### Comment R1-1: The offline effect-label protocol is underdefined.

**Response.** We agree. The revised draft defines the Stage 5 effect-label protocol through the primary risk `R0`, the risk difference `Delta R0`, and the beneficial/harmful/no-risk sign rule. It also states that the sensitivity risks R1-R5 are audit-only and that labels are never guard inputs.

**Changes made.** Added label protocol details in Problem Setting and Experimental Setup.

**Status.** Resolved for the current manuscript.

### Comment R1-2: Rule freezing and tuning history are not transparent enough.

**Response.** We agree. The revised draft now states that the full 68,298-row transfer keeps the Stage 10.8 policy frozen and reports no rule search, threshold expansion, or label use during rule execution.

**Changes made.** Added policy-freeze wording in the Method section.

**Stage 4' update.** The Method section now states that the rule and thresholds are fixed before the full-candidate evaluation and are not adjusted using full-pool labels.

**Status.** Resolved for the current bounded manuscript; supplementary artifact identifiers can still be added during final packaging.

### Comment R1-3: Ablations do not isolate rule components.

**Response.** We agree. The revised draft adds a full-pool component-control table using the existing Stage 10.17 audit. It shows that positive-only, front-view-only, risk-tail-only, secondary-risk removal, quality-bucket promotion, and broad defer removal all contaminate the accept set.

**Changes made.** Added `Rule-Component Controls` subsection and table.

**Status.** Resolved for the current manuscript.

## Response to Reviewer 2: Domain

### Comment R2-1: Related work does not yet defend novelty.

**Response.** We agree. The revised draft expands related work in two directions: learned LiDAR-camera calibration as candidate generation, and selective/reject-option/risk-control methods as the conceptual abstention lineage. We added verified references for CalibNet, LCCNet, SelectiveNet, conformal risk control, and error/OOD monitoring.

**Changes made.** Expanded the LiDAR-camera calibration paragraph and the selective update / risk-control paragraph.

**Status.** Partially resolved. A later revision can still add a deeper runtime-safety-monitoring subsection if space permits.

### Comment R2-2: Cross-source and cross-detector evidence are blocked.

**Response.** We agree. The revised manuscript keeps this as a boundary rather than claiming success. The I2PNet and second-detector limitations remain explicit.

**Changes made.** Maintained bounded generalization wording and updated the conclusion to state that broader validation is unsupported by the current evidence.

**Status.** Partially resolved by claim narrowing, not by new evidence.

## Response to Reviewer 3: Practical Perspective

### Comment R3-1: Operational utility is not quantified.

**Response.** We agree. The revised draft adds the operational footprint of the current policy: 332 accepts out of 68,298 candidates, 0.4861% candidate coverage, 6.3492% beneficial coverage, and the composition of non-accept candidates. It also adds qualitative examples showing candidate projection, semantic support, temporal context, and offline effect-label examples.

**Changes made.** Added operational footprint paragraph and an `Operational Examples` subsection in the Results section.

**Status.** Resolved for the current draft. Per-scene or per-drive summaries can be added later if they become available.

### Comment R3-2: Defer and diagnostic handling are vague.

**Response.** We agree. This revision clarifies that missing evidence, hard risk/conflict, secondary risk, low confidence, and generic uncertainty lead to defer, while diagnostic rejects are not deployment-level permanent rejects.

**Changes made.** Clarified defer/quality/diagnostic states in the Method section.

**Status.** Partially resolved.

## Response to Devil's Advocate

### Comment DA-1: The paper may look like a narrow audited bucket rather than a general method.

**Response.** We accept this risk. The revision strengthens the method contract and ablation evidence while preserving the bounded claim. It does not pretend that the blocked external axes are solved.

**Changes made.** Added policy materialization, operational footprint, component controls, and a bounded conclusion.

**Status.** Partially resolved. The strongest remaining defense would be either a clean second-axis validation or a clearer benchmark/controller framing.

## Open Items Carried Forward

- Optional second camera-sensitive detector or cleaner second candidate-source axis.
- Official venue formatting.
