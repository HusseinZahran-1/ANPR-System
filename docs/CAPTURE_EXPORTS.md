# Image and XML exports

The image demo and completed camera captures save the original JPEG/PNG
and an XML summary automatically. Use `/settings` to choose the folder for new
exports. Leave the folder blank to use `ANPR_EXPORT_DIR` or the project default
`data/processed/anpr_exports`. Existing files stay in their original folders.

```text
data/processed/anpr_exports/
  2026-11-18/
    ANPR_1200345_Car.jpg
    ANPR_1200345_Car.xml
```

PNG uploads keep their original PNG bytes and extension. Each pair shares
the basename `ANPR_<full-plate-reading>_<type>`, preserving
leading zeros. Uncertain or missing attributes use `Unknown`; the capture ID
fills the plate position when there is no usable reading. All exports saved on
the same day go into one folder dated in the Asia/Amman time zone. When a name
is already in use on the same day, both new filenames add the capture ID.
The XML is published after the original image. Camera exports retain the camera
event ID and stay linked to the live timeline. An empty detection still produces a valid bundle.
A failed export returns an error. The camera inbox retains the original
received image for troubleshooting.

XML schema version 1 contains the source, timestamp, camera ID when available,
date folder and filenames, original filename, byte count and SHA-256,
full plate reading and parts, coordinates, OCR and detector evidence, validation
and review decisions, and the selected vehicle's broad type and associated plate indexes. Unknown
attributes and ambiguous plate parts are represented by empty elements.

The [versioned inference API](INFERENCE_API.md) keeps its default inference-only
behavior. Add multipart field `save_xml=true` to save a bundle on request.
The `export` response contains the capture ID, date folder and both filenames. The API
console under `/api` can issue a dedicated client key and test either mode.

Older per-capture exports may be migrated by an operator. The live view reads the local
`.legacy-index.json` mapping for captures moved into a date folder.


## Camera-style XML, names and output selection

Open `/settings` from the server computer using `localhost` or `127.0.0.1` for
keyless access. Connections from other devices and through a proxy use the site
administrator key. Choose Image and XML, Image only, or XML only. A custom
filename prefix uses PREFIX_YYYYMMDDhhmmssSSS_PLATE,
with the capture time in Asia/Amman. Camera FTP format defaults to the prefix
JO_MVTC_BAYADER. Both files share the same basename. A collision adds the
capture ID. If no usable plate text exists, the capture ID occupies the plate slot.

Camera FTP format uses the FTP root and camera field names, including dateTime,
licensePlate, pictureInfoList, and country. Unsupported measurements and camera
hardware metadata are empty. With Image and XML selected, the XML references
the original scene and, when a plate box is available, a `_plate.jpg` crop.
The two entries use the camera types `licensePlatePicture` and `detectionPicture`.
XML-only exports have no picture entries. Verify empty-field handling and the
generated picture filenames with the receiving system before deployment.

POST /v1/predict accepts multipart export_mode=image, xml, or both. The old
save_xml=true still requests both. Without either option v1 does not export.
The operator can update `export_folder`, `export_name_template`, `export_prefix`,
`export_mode`, and `export_xml_format` via `PUT /ops/export-settings` with `X-Site-Admin-Key`, or with
`X-ANPR-Local-Settings: 1` over a direct loopback connection.

Set `export_name_template` in Settings to change the entire basename. For
example, `{prefix}_{timestamp}_{plate}` renders
`JO_MVTC_BAYADER_20260927144306964_1330304` with the camera defaults.
Available tokens are `{prefix}`, `{timestamp}`, `{plate}`,
`{vehicle_type}`, `{camera_id}`, and `{capture_id}`. The template
also accepts a literal name and strips a trailing JPEG, PNG or XML extension.
File extensions come from the selected
output mode. Names that collide still receive a capture ID suffix.
The authenticated `POST /ops/export-settings/preview` returns a
synthetic example independent of the current settings.

Exports follow the configured output mode without waiting for a manual review.

## Pull files into a consumer folder

Choose an export folder writable by the ANPR service. A consumer on the same PC
can read it directly. For a consumer on another PC, use a Windows share that
the consumer can read. The share can point to the export folder on the ANPR PC,
or ANPR can export to a share already writable by its service account.

Run the copy on the consumer PC with its own destination path. For example:

```powershell
robocopy '\\ANPR-PC\Exports' 'D:\Company\ANPR' *.jpg *.png *.xml /S /XO /R:2 /W:2
```

The dated subfolders and matching image/XML names are preserved. The consumer
can watch for the XML file when processing image-and-XML exports because ANPR
publishes the referenced images before the XML.

On Windows, new exports inherit access from their dated export folder. Configure
read permissions on the folder and the Windows share for the consumer account.
