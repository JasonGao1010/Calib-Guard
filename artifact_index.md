# Artifact Index

## restart_opening

- Status: active.
- Purpose: select the new topic and verify that its minimum experiment is
  scientifically meaningful and executable.
- Canonical files:
  - `README.md`
  - `state.md`
  - `task_plan.md`
  - `docs/restart_20260716/research_restart_charter.md`
  - `docs/restart_20260716/failure_register.md`
- Pending:
  - topic comparison;
  - asset feasibility report;
  - clean protocol;
  - opening decision JSON;
  - minimal pilot plan.

## historical_integrity_incidents

- Status: verified Tier-2 forensic evidence.
- Canonical files:
  - `outputs/aaai_p3_label_leakage_incident.json`
  - `outputs/aaai_historical_controller_label_circularity_incident.json`
  - `outputs/aaai_p3_source_and_context_confounding_audit.json`
  - `paper/aaai2027/reviews/round1_devil.md`
- Allowed use: prevent recurrence and explain route retirement.
- Forbidden use: support a new positive method, controller, safety, or
  generalization claim.

## historical_effect_recovery

- Status: Tier-2 descriptive evidence.
- Canonical files:
  - `outputs/aaai_p1_evidence_recovery_report.json`
  - `outputs/aaai_p2_effect_label_sensitivity_report.json`
  - `outputs/aaai_p2_risk_view_counts.csv`
  - `outputs/aaai_p2_effect_margin_counts.csv`
- Allowed use: understand old proxy behavior and design the new metric audit.
- Forbidden use: train, select, calibrate, or evaluate the new route.

## retired_papers

- Status: retired; not submission-ready.
- Locations:
  - `paper/aaai2027/`
  - `paper/cvpr2027/`
- Notes: text, figures, tables, claims, and readiness outputs belong to the old
  invalidated route. A new paper namespace will be created only after a new
  result passes.

## legacy_stage_outputs

- Status: Tier-2 historical archive.
- Location: old `outputs/stage*`, historical scripts, caches, and reports.
- Notes: retain for provenance and debugging. Do not treat a historical
  `ready=true` flag as current scientific evidence.

## restart_v1

- Status: reserved, empty by design.
- Planned locations:
  - `configs/restart_v1/`
  - `scripts/restart_v1/`
  - `outputs/restart_v1/`
- Promotion rule: an artifact enters this family only if it is rebuilt from
  declared raw inputs under the new protocol and passes lineage checks.
