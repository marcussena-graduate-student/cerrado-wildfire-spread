#!/usr/bin/env python3
"""Download the Cerrado wildfire spread dataset from Zenodo."""

import os
import urllib.request
import hashlib

# TODO: update with the real Zenodo DOI and file URL after upload
ZENODO_DOI = "10.5281/zenodo.XXXXXXX"
ZENODO_URL = "https://zenodo.org/records/XXXXXXX/files/cerrado_wildfire_dataset.zip"
EXPECTED_SHA256 = "TODO_FILL_AFTER_UPLOAD"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "cerrado_wildfire_dataset.zip")


def download():
    if os.path.exists(OUTPUT_FILE):
        print(f"File already exists: {OUTPUT_FILE}")
        return

    print(f"Downloading from {ZENODO_URL} ...")
    urllib.request.urlretrieve(ZENODO_URL, OUTPUT_FILE)

    # verify integrity
    sha = hashlib.sha256(open(OUTPUT_FILE, "rb").read()).hexdigest()
    if EXPECTED_SHA256 != "TODO_FILL_AFTER_UPLOAD" and sha != EXPECTED_SHA256:
        raise ValueError(f"SHA256 mismatch: expected {EXPECTED_SHA256}, got {sha}")

    print(f"Downloaded to {OUTPUT_FILE}")
    print("Extract with: unzip cerrado_wildfire_dataset.zip")


if __name__ == "__main__":
    download()
