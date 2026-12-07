# Automatic OCR learning and approval

Open `/models` from the Operations workspace for training counts, the active
checkpoint, and the latest comparison. The local operator can use the page
without a key from `localhost` or `127.0.0.1`. Remote access uses the site
administrator credential. No endpoint accepts uploaded checkpoints.

In Live camera, review a readable Jordanian plate and transcribe it from the
image. Check the crop confirmation only when the displayed crop contains the
whole plate it describes. Older reviews without that confirmation remain in
the review archive. The worker verifies the saved image digest, crop, and
label, then screens repeat identities, duplicate or similar crops, and nearby
captures from the same camera. The same plate identity always maps to the same
split. Reviewed identities from the baseline inventory are excluded.

## Prepare a private baseline inventory

Use the exact labels for the configured initial OCR checkpoint and include the
project's protected validation and test identities. Supply CSVs that contain
`normalized_text`. The command reads label metadata only.

```powershell
python -m app.ocr.learning_inventory --checkpoint <configured-ocr.pt> --labels <baseline-labels.csv> <protected-labels.csv>
```

Copy the resulting `baseline-inventory.json` to `data/processed/ocr_learning`
in the Windows installation. Keep it private. It contains digests of plate
identities and is bound to the configured baseline checkpoint's SHA-256. The
worker waits when the inventory is missing or belongs to a different model.
`OCR_BASELINE_INVENTORY` overrides its path. `OCR_LEARNING_DIR` overrides the
registry directory. `OCR_AUTO_TRAIN=false` disables automatic training while
retaining the current approved model.

## Training, comparison and approval

- The service checks the review queue at startup and approximately every two
  minutes. Training starts at 24 distinct training identities and 20 distinct
  held-out identities. Later runs wait for five new identities in each split.
- A separate CPU process fine-tunes the CTC head for three deterministic
  passes with the rest of the CRNN frozen. Only training crops update weights.
  Both models read the same held-out crops using the configured OCR geometry.
  Results are crop-level OCR measures for this reviewed data.
- To be eligible for approval, the new model must fix at least five previously
  incorrect complete readings, preserve every previously correct reading, and
  lower total character error. At least one fix must be on a newly held-out
  identity. The full set is reused to check regression, and the UI reports
  the fresh subset separately. A candidate that fails stays inactive.
- **Approve and use new model** verifies the checkpoint and comparison against
  the currently active baseline. New recognition requests take the approved
  checkpoint automatically, including after a restart. **Reject** leaves the
  current checkpoint in use. Store the learning directory with the deployment
  data to preserve decisions and weights when moving an installation.

The registry, logs, and versioned training artifacts stay under the learning
directory. Detection, country validation rules, and camera ingest settings
are managed independently.
