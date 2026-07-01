# Stage 4b Paper-Facing Repackaging Log

Revision date: 2026-06-26, Asia/Shanghai

Revised manuscript: `main.tex`

Status: **completed for current draft**

## Purpose

This pass responds to the concern that the manuscript read like a workspace progress record. The numerical claims and evidence boundaries were preserved, but the paper language was rewritten around the research problem:

> pre-writeback risk control for online LiDAR-camera extrinsic updates.

## Main Repackaging Decisions

- Replaced project-stage language with paper-facing terms:
  - "fixed offline effect protocol" instead of internal stage labels.
  - "fixed rule controller" and "decision rule" instead of policy-freeze narrative.
  - "decision subset", "accept subset", "deferred set", and "flagged candidates" instead of bucket vocabulary.
  - "offline evaluation" instead of audit wording inside the paper.
  - "auxiliary representation analyses" instead of side-route language.
- Removed placeholder figure wording from captions.
- Moved manuscript figure inputs into `paper/cvpr2027/figures/` and changed `main.tex` to use local `figures/...` paths.
- Rewrote the abstract, introduction, problem setting, method, experimental setup, learning section, generalization boundaries, limitations, conclusion, data statement, and AI disclosure.
- Preserved the bounded claim:
  - full candidate set: 68,298.
  - direct writeback: 5,229 beneficial / 4,334 harmful / 58,735 neutral.
  - main accept subset: 332 beneficial / 0 harmful / 0 neutral.
  - beneficial coverage: 6.3492%.
  - 95% upper contamination-rate bound: 0.008983.
  - no cross-source or cross-detector success claim.
  - no learned accept expansion claim.

## Current Remaining Work

The manuscript text is now paper-facing. At this snapshot, the figure PDFs still came from earlier report figures. Stage 4c later rebuilt the paper-local figures with compact English labels.
