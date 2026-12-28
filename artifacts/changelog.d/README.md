# Changelog fragments

One file per change a reader would notice, named `<name>.<category>.md`, where
`<category>` is one of `added`, `changed`, `deprecated`, `removed` or `fixed`
(the Keep a Changelog headings `docs/reference/changelog.md` uses). The file holds one or
more top-level `- ` bullets written as they will read in `docs/reference/changelog.md`,
with LF line endings and no headings.

At release, `python scripts/assemble_changelog.py --version X.Y.Z --date
YYYY-MM-DD` inserts `## vX.Y.Z (YYYY-MM-DD)` below `## [Unreleased]`, one `###`
block per category in the order above and fragments sorted by file name within
a block, and deletes the fragments it used. This file is not a fragment and
stays.

One-time exception (Hamm 2026-11-30), with the file budget full (O-BUDGET):
seven bullets were appended to existing fragments of their category, since a
fragment's file name never reaches the changelog. Those bullets are P-070,
P-071, P-072, P-073, P-077, the dashboard Notebooks tab and `BackgroundNoise`.
They went into `hei_etude_digest_xbounds.changed`,
`recurrent_backend_auto.changed`, `kernel_lfp.added` and `p069_hdp_refusals.fixed`.
The record is in ISSUE_LOG P-072. The one-file-per-change rule above still holds.

On 2026-12-27, with the file budget full again, the eleven 0.5.20 fragments were
joined unchanged into `v0520.added`, `v0520.changed` and `v0520.fixed`.
