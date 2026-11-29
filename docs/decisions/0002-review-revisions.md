# 0002 Revisions after external review of v0.2

Date: 2026-11-29. Status: accepted.

An external review of the v0.2 specs found that the holdout rule blocked live monitoring and allowed repeated peeks, the metals cross-check paired daily spot with monthly averages, one universal trading gate was applied to every claim, bar and fill timing was ambiguous, and the chartbook and two analyst workflows were missing.

Changes: three data-access modes with a bounded 2022–2025 holdout and locked hypothesis families; series types kept separate with aligned, minimum-overlap cross-checks and a source investigation milestone; claim-specific comparators with an insufficient-evidence verdict; explicit bar timestamps, a single comparison cutoff and recorded fills; scenario records with replay, an early drawing spike, Elliott Wave and cycle-low workflows; explicit run keys, snapshot ids covering curation settings, atomic snapshots and URL redaction; Phase 3 reduced to three end-to-end examples.

Not adopted: automatic Elliott Wave counting. Counts are recorded by the owner as scenarios and scored on outcomes, because automated counts are not reproducible in a way that tests anything the analyst actually does.
