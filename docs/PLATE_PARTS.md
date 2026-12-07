# Separate plate code and number

Each final `ocr_results` entry now includes `plate_parts` in the manual demo,
general prediction and camera ingestion. Existing `text` remains unchanged.
Both the demo and live view display the separate code and number. Archived
older events without these fields derive them from the saved OCR text when
the live history is requested. The original archive remains intact.

```json
{
  "text": "CD90001",
  "plate_parts": {
    "full_text": "CD90001",
    "plate_code": "CD",
    "plate_number": "90001",
    "split_basis": "recognized_authority_prefix",
    "requires_human_review": true
  }
}
```

All parts are strings, preserving leading zeros. The final OCR reading is split
after any optional visual authority reader has selected its output. A separate
possible-authority suggestion does not replace the reading or provide a code.
There is no automatic C0-to-CD, 5N-to-SN or 5S-to-SN substitution.

The text-only helper uses the project's existing authority-code list, or an
explicit numeric separator such as `12-90001`. Seven-digit numeric readings
use the project's two-digit-code/five-digit-number assumption, exposed as
`numeric_2_plus_5_assumption`. This is inferred formatting metadata, not a
separate visual prediction, calibrated confidence or verification of country.
For compact numeric strings of five or six digits on wide crops, the
pipeline can suggest a boundary using a dominant gap between CTC emission
centers. It requires the spatial token reading to exactly match the final
OCR text. This returns `split_basis=visual_ctc_gap` and retains the
review requirement. Otherwise an ambiguous string returns null parts with
`split_basis=unresolved`. The UI offers both possible groupings for either
case. On Live, the selected grouping can be saved with the visual review.
Reopening that capture shows `reviewed_explicit_separator` if the reviewed
digits match the original reading. The demo selection is a preview.

The 14-view camera development replay supplied 13 correct proposals. One
one-digit-code plate had an incorrect full OCR reading. The replay uses
already reviewed images from one camera and gives only limited one-digit
coverage. It does not measure independent field accuracy or country.

Split confirmation is separate from country verification. The original
reading stays in the archive.
