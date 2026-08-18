# T3 Independent Validation Report

## Overall assessment: Ready to share

The saved T3 artifacts were independently re-read and reconciled against the locked T2 corpus. 24 of 24 checks passed. The released modelling candidate contains 81,888 unique record IDs and 72,998 split groups.

## Methodology review

The audit answers the required T3 question at the email-record grain. It separates exact, whitespace-normalized, case-folded, template-equivalent, and screened near-duplicate relationships. The deletion rule is deterministic, label conflicts are quarantined rather than majority-voted, and high-similarity rows are retained but grouped for the later split.

## Calculation spot-checks

- Locked input SHA-256: `verified`.
- Input population: 82,486 records; class 0 = 39,595; class 1 = 42,891.
- Record disposition: retained = 81,888; removed duplicate = 598; quarantined conflict = 0.
- Released population: 81,888 records; class 0 = 39,254; class 1 = 42,634.
- Verified near-duplicate edges: 13,568; cross-label edges = 0.

## Issues found

No blocking calculation, containment, notebook-structure, or corpus-lineage issue was found.

## Required caveat

Near-duplicate screening is a high-precision locality-sensitive screen, not proof of exhaustive semantic equivalence. Dense candidate buckets are disclosed separately, while deterministic fingerprint and template grouping remain fully enforced.

## Decision

`READY_TO_SHARE`. T4 may proceed only if `split_group_id` is held atomic before TF-IDF is fitted on the training partition.
