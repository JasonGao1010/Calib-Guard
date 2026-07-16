# Invalid 44-feature P3 snapshot

These files preserve the compact paper-facing statistics that existed before
the 2026-07-16 feature-lineage audit. They are retained only to document the
incident and to support an explicit before/after corrective comparison.

They are **not valid scientific evidence**. The historical feature manifest
includes `coverage_category`, whose definition reads the offline R0 effect
label directly and also uses R1/R5 audit labels. Consequently, every learned
P3/P3-v2 statistic in this directory is marked `.invalid`.

The large contaminated OOF and bootstrap tables are deliberately not copied.
Their original hashes are recorded in the incident and reproducibility
records. The valid replacement is the leakage-repaired 43-feature canonical
artifact family generated after this snapshot.
