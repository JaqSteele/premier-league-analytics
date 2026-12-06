# M1-A workflow clarification (2026-12-06)

**Change.** Verification outcomes for the M1-A spot-check are recorded in `m1a_verification_results.csv`, not in the `ref_*` and outcome columns of `m1a_spot_check_sample.csv`.

**Why.** The sample and its metadata are evidence: the metadata records the sample's SHA-256 (`1d4b4f5618330b60bbd4a40b015463fc70a4267876e72029b5f2519a5cb91f8f`) and the Git state at generation. Filling in the sample's own columns would change that hash and break the link between the two files. A separate results file keeps the evidence byte-for-byte intact. It also keeps what external sources showed apart from what our dataset says.

**What the original metadata says.** Its `status` field states that no match is independently verified "until its ref_* columns and verification_status are filled from an external source". That describes the original sample-generation design, written before this change was approved. It is not rewritten, because altering committed evidence after the fact would weaken its provenance. The intent is unchanged: nothing counts as verified until reference values from an external source are recorded. They are recorded in the results file.

**Status of the sample's own columns.** The `ref_*` and outcome columns in `m1a_spot_check_sample.csv` stay empty and `pending` permanently. They are not a verification record.

**Authority.** `m1a_verification_results.csv` is the authoritative record of verification outcomes. It is checked against the immutable sample by `scripts/validate_m1a_results.py`. The rules are in `m1a_verification_guide.md`.

**Timing.** This change was approved before any match was verified. No verification result has been recorded in either file.
