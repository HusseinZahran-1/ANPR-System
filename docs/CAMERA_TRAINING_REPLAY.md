# December camera training and validation

The November camera archive supplied 48 crops for visual review. Selection used
the archived detector box to locate the plate. The review sheets exposed
neither the camera text overlay nor the OCR output. The reviewer recorded the
transcript before comparing models. Review was performed by the assistant,
without independent human sign-off.

Twenty-five distinct Jordanian numeric identities entered OCR training,
including three two-row plates. Eighteen crops matched an existing, protected
or established development identity. Four were unreadable or empty and one
repeated an already selected identity. The resulting manifest has 1,057 train
crops and 110 unchanged validation crops, with no shared text identities and
no exact or configured perceptual-similarity matches across splits. For
detection, 12 corresponding full scenes received a separate visual check of
the plate box and were added to training. The 24 detector validation
images and labels were preserved byte for byte.

## Checkpoint comparison

| Reused development measure | Active weights | Candidate weights |
| --- | ---: | ---: |
| OCR exact, 110 crops | 95/110 | 95/110 |
| OCR character error rate, 110 crops | 4.80% | 4.94% |
| OCR-only replacement, exact on 22 readable camera views | 21/22 | 21/22 |
| Primary detector mAP50, 24 labeled scenes | 58.50% | 72.14% |
| Primary detector mAP50–95, same 24 scenes | 42.20% | 48.45% |
| Primary detector matches at deployed 0.25 threshold | 14/24 | 13/24 |
| Primary detector replacement, exact on 80 established scene views | 67/80 | 70/80 |
| Primary detector replacement, exact on 22 readable camera views | 21/22 | 21/22 |
| Primary detector replacement, localization and exact reading on 10 additional external views | 6/10 | 7/10 |

OCR is a five-epoch CRNN fine-tune from the active checkpoint, selected at epoch
two. The detector is a three-epoch YOLOv8n fine-tune with seed 42, training
image size 960, and inference comparison at 1280. The standalone detector
comparison uses the same labels and no application plate cap. At the
operating threshold both primary checkpoints returned zero unmatched or
duplicate boxes on the positive-only 24-scene set. The detector-only
replacement also produced zero detections on ten inspected camera controls
selected from previously empty results.

The same pipeline with only the primary detector replaced recovered three
exact readings on the established replay and kept all previously exact
readings. On the additional external group it recovered one exact reading
and removed one wrong box. Replacing the final recovery
checkpoint instead lost two previously exact readings in a ten-view
external development cohort. The camera run uses the same camera and
lighting distribution as the reviewed training additions. The authority
probe has five reused views and both candidates preserved all five readings.
The new primary detector reduced foreign readings matching Jordan's format
from eight to six out of nine reviewed foreign views. Six still matched,
so the result does not establish country recognition. These results support
staging the primary detector for comparison while retaining the active
settings. For an isolated staging process, set `CAMERA_DETECTOR_PATH` to the
candidate weights and use an isolated archive and export directory.

Three corrected development scenes passed the actual camera HTTP upload,
latest-event feed, original-image retrieval and split plate response in an
isolated test application.

The post-training audit matched all 7,191 original file hashes. Protected
names were enumerated from directory metadata and compared using trusted
historical digests. The project held-out test files stayed sealed. Images,
individual transcripts, private reports and weights remain in the local
workspace.
