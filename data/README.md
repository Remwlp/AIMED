# Data

This directory contains only project-added annotations and training
projections. It does not redistribute M2SaG images.

- `annotations/m2sag_train_role_candidates.jsonl`: fixed same-post role
  candidates used only by the frozen training scorer.
- `annotations/m2sag_test_role_candidates.jsonl`: fixed candidate clusters for
  the target-binding diagnostic.
- `projections/role_initialization.jsonl`: role-aligned initialization records.
- `projections/stability.jsonl`: base-correct stability anchors.
- `projections/role_coverage.jsonl`: low-rate role-coverage records.

Each record refers to an official M2SaG image by `image_id`. Set
`M2SAG_ROOT` to a directory containing `train.tsv`, `val.tsv`, `test.tsv`, and
either `image/` or `images/`.

Candidate cards, gold targets, the scorer, and projection records are
training-only. The inference entry point reads only the original post image and
text.
