# Changelog

## Unreleased — Evaluation foundation

- Added deterministic IoU matching and precision/recall/F1 evaluation.
- Added a synthetic benchmark with an intentional failure frame.
- Added dataset fingerprints, stable experiment IDs, and metric comparisons.
- Expanded the test suite from six to ten tests.
- Added CSV/JSON ingestion for real benchmark annotations.
- Added validation for duplicate tracks, malformed boxes, and invalid frames.
- Required licensing and source provenance in fingerprinted benchmark manifests.
- Added deterministic train/validation/test partitions and expanded the suite to 14 tests.

## 1.0.0 — Portfolio release

- Added unit tests for bounding-box math, smoothing, and frame clamping.
- Added tests for quality metrics and review-queue prioritization.
- Added continuous integration and a live pipeline case study.
- Documented the privacy boundary for video, weights, and generated artifacts.
