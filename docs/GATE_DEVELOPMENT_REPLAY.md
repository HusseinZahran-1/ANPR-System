# December gate development replay

The local archive contains 1,471 analyzed events with matching stored image
hashes. Three events repeated an image byte for byte. After skipping exact
duplicates and screening against the known raw and protected-image hashes,
1,252 unique captures dated 19–30 November remained. Protected image pixels
were not opened.

A diagnostic sample used two chronological positions per day, selected
before examining the pipeline outputs. Reference readings came from visual
inspection of the plate area. This was an assistant review without independent
signoff. The initial review sheets included a camera-generated text banner.
For the replay, each scene ran both unchanged and with its top 5% masked in a
derived copy. Both runs produced identical full readings.

| Observation | Result |
| --- | --- |
| Exact full reading | 21 of 22 readable views |
| Readable identities | 21 distinct transcriptions across 22 views |
| Known OCR training overlap | 3 views in the audited OCR training manifest |
| No visible plate | Both examples produced zero detections |
| Remaining text error | One substituted digit on a small two-row motorcycle plate |

This small single-camera development replay does not establish an independent
field rate. Repeated vehicles and earlier development exposure remain
possible. It does not measure country rejection or nighttime accuracy.

## Candidate experiments

The OCR crop comparison held the selected detector boxes fixed. For either
layout v4 or v5, 0%, 5% and 10% crop padding each scored 21/22 exact. At 15%
padding both layouts scored 19/22. None corrected the motorcycle error.

A separate numeric boundary probe tests the strongest gap between adjacent
CTC emission centers. It requires the spatial token sequence to agree with
the final OCR text, requires a supported prefix and suffix length, and
abstains when another gap is too close. The probe proposed the visually
reviewed boundary on all 8 five- or six-digit examples whose text was
already correct and whose split was unresolved. All eight had two-digit
prefixes. Thresholds were explored on these same examples. Before runtime
use, evaluate on fresh vehicle-grouped images with one-digit prefixes,
two rows, perspective changes, and correctly transcribed examples where the
gap rule should abstain. Track wrong splits separately from coverage.

Eight saved review records had matching image hashes, with one inconsistent
readable label and two exact matches to raw files. They remain quarantined.
No captures were admitted to training in this round. All 7,191 original raw
file hashes matched. No checkpoint or runtime behavior changed.
