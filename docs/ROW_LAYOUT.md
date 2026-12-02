# Optional geometry-based two-row layout

`rectify_unfold_rows_v4` is an experimental OCR layout override. It remains
opt-in; the configuration default retains `rectify_unfold_wide_v3`. A later
local pilot combines v4 with the separately validated optional detector fallback.
No detector or OCR checkpoint is replaced by this change.

The existing aspect-only preprocessing can miss two-row plates whose crop is
wider than 1.8 times its height. The new mode considers crops with aspect ratios
from 1.8 to below 3.2, finds dark connected components, and requires two vertically
separated groups with compatible heights and overlapping horizontal spans.
At least two components above and three below are required. The split is placed
between their vertical extents, then the entire upper image is placed before the
entire lower image without deleting source regions or mirroring characters.
When evidence is insufficient, the mode uses the existing v3 transform exactly.
This uses image geometry only, without expected transcripts or OCR confidence.

`propose_two_row_cut` returns its component evidence and cut. `unfold_at_cut`
returns the transformed image and piecewise source-to-output mapping in
pixel-edge coordinates. Crop coordinates remain available independently from
detector boxes. The mapping is not a claim to localize individual OCR glyphs.

To try the override with compatible private checkpoints, set the private `.env`
value and restart the manually operated server:

```dotenv
OCR_LAYOUT_MODE=rectify_unfold_rows_v4
```

Record the override when comparing checkpoint results. The response metadata
exposes the configured OCR layout. The saved v4 primary CRNN weights retain their
original training metadata; this experiment changes preprocessing explicitly.

## Development evidence

The prototype and actual application were checked separately. Five proposals
occur in 1,032 training crops and none in 110 existing validation crops. All five
proposals were visually inspected. Four previously incorrect numeric readings
become correct, with no correct-to-incorrect changes. Including the existing
optional authority reader, training exact counts change from 1,005/1,032 to
1,009/1,032; validation remains 96/110. These are reused training-fit and
development counts, not independent accuracy. Three gains are from the newly
reviewed numeric batch and one from the preceding public numeric batch.

The five reused authority probe views remain 5/5 with the optional prefix reader.
All four scene regression cohorts remain 40/45, 12/14, 5/5 and 10/16. The frozen
camera cohort remains 112/113 readable exact and 4/5 no-visible-plate views empty.
Ninety-eight readable camera views have OCR training identities; the remaining
15/15 are separate from that training manifest but not independently sampled.
Across 920 derived perturbation views of existing validation/probe crops, every
final text is identical between v3 and the new mode. The earlier authority
perturbation sensitivity remains unresolved. Reused authority and foreign full
scene texts are also identical; 8/9 foreign views still match a Jordanian text
format. Country remains unverified and review is required.

## Full-scene detector limitation

Real-model HTTP uploads of all fourteen newly reviewed external source scenes
return HTTP 200 but **zero detections and zero OCR outputs in both layouts**.
No end-to-end improvement on these external scenes is established. The manual
demo uses the configured camera detector. On a diagnostic source, neither the
camera detector nor the older general detector yields a box at confidence 0.25;
lower-score boxes do not localize the visible plate. Blindly reducing confidence
is not supported by this observation. The crop improvement does not solve
this detector failure by itself. A later primary-first fallback recovers four
of ten reviewed external detector-validation scenes without the measured older
scene regressions; see [fallback evidence](FALLBACK_DETECTOR.md).

The test uses manual demo uploads without archiving them; the physical-camera
event log hash is unchanged. These sources were assigned to OCR training, so
this is a pipeline diagnostic rather than independent evaluation. Their
upstream boxes have been reviewed only as OCR crop envelopes, not certified as
new detector training ground truth. Detector annotation review and a controlled
training expansion are still needed. Images, labels, weights and private
per-image reports remain local; original and external held-out test pixels
remain unopened.

## Recovery-only v5 pilot

`rectify_unfold_rows_v5` admits wider connected components and glyphs further
left than v4. It falls back to v4 without a geometric row proposal. The measured
composition applies it only to the final recovery detector stage, preserving
v4 on primary and first-fallback crops. OCR weights remain frozen.
See [recovery ablations and evidence](RECOVERY_AND_FRAGMENTS.md).

## Compact crop pilot

`rectify_unfold_compact_v6` uses a cut at 42% of the crop height when the
crop is at least 30 pixels tall, the width-to-height ratio is below 1.8,
and the existing rectifier finds no elongated single row. Other crops use
v4. The transform uses geometry alone and preserves the order of the two
pieces. For an isolated camera replay, set
`OCR_LAYOUT_MODE=rectify_unfold_compact_v6` with the active OCR checkpoint.

An assistant visually transcribed the sampled crops before running OCR.
The sample included 16 readable two-row views and 17 readable single-row
controls with compact detector boxes. Three unreadable or non-plate
crops were excluded. The nine screened two-row views had distinct
transcripts and no known membership in the inspected model data or earlier
development samples.

| Full-scene replay | Active OCR with v4 | Active OCR with v6 |
| --- | ---: | ---: |
| All reviewed two-row views | 13/16 | 15/16 |
| Nine screened two-row identities | 6/9 | 9/9 |
| Compact single-row controls | 16/17 | 16/17 |
| Earlier camera replay, readable views | 21/22 | 22/22 |
| Established positive development scenes | 67/80 | 69/80 |
| Authority probe | 5/5 | 5/5 |

The 42% crop corrected three screened two-row readings but added a digit
to one previously correct reading in the remaining seven two-row views.
Three established scenes also lost an exact reading, despite the net
gain across that cohort. The nine foreign controls produced eight
Jordanian-format matches under both settings. These replays cover one
camera and reused development data. Four corrected camera cases passed
HTTP upload, the latest-event feed, original image retrieval, and the
separate plate code response with isolated storage.

The disjoint training review admitted eight verified two-row identities
from 24 additional compact crops. The targeted set has 1,065 train and
110 validation crops. The 110 validation rows match the parent manifest.
The split audit found zero shared identities, exact duplicates, or pairs
meeting the configured perceptual similarity threshold.

Two CRNN fine-tunes used v6 preprocessing and the same warm start. The
first used 1,057 train crops and selected epoch two of four. The targeted
run used 1,065 train crops and selected epoch four of four. Both reached
96/110 exact and 4.51% CER with v6. The active model on those same crops
reached 96/110 and 4.09% CER with v4, and 96/110 and 4.80% CER with v6.
The two fine-tunes both reached 22/22 in the earlier camera replay and
15/16 in the compact two-row replay. Across the 80 established scenes,
the first fine-tune scored 67 and the targeted fine-tune scored 65.
The compact pilot remains opt-in with the active weights. Applying it together with the recent
detector candidate yielded 67/80 exact across the established scene replay,
compared with 69/80 for the compact crop pilot alone and 70/80 for the
detector candidate alone. The existing production configuration was retained.
