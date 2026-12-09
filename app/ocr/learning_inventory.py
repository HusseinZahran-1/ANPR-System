"""Build a private identity exclusion inventory from reviewed split metadata only."""

import argparse
import csv
import json
from pathlib import Path
import re

from app.ocr.learning import file_digest, identity_digest, inventory_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=inventory_path())
    options = parser.parse_args()
    identities = set()
    for path in options.labels:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if "normalized_text" not in (rows.fieldnames or []):
                parser.error(f"Missing normalized_text column in {path}")
            for row in rows:
                text = row["normalized_text"].strip().upper()
                if re.fullmatch(r"[A-Z0-9]+", text):
                    identities.add(identity_digest(text))
    if not identities:
        parser.error("No reviewed identities found in the label metadata")
    document = {"checkpoint_sha256": file_digest(options.checkpoint), "identity_sha256": sorted(identities)}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")
    print(f"Prepared a private inventory of {len(identities)} excluded identities.")


if __name__ == "__main__":
    main()
