"""
A0_download_datasets.py
=======================
Step A0 of the ant_survival pipeline.

Downloads the Dryad DATA.zip archive containing all raw datasets used by
Riskas et al. (2026) and extracts it into the DRYAD_DATA/ directory located
at the root of the paper/ folder.

Behaviour
---------
1. If DRYAD_DATA/ exists and is non-empty  → skip everything, print notice.
2. If DATA.zip exists but DRYAD_DATA/ does not → extract only.
3. If neither exists                         → download, then extract.

Usage
-----
    python src/A0_download_datasets.py

The script can be run from any working directory; all paths are resolved
relative to the location of this file.

Dependencies
------------
Standard library only (urllib, zipfile, pathlib, hashlib, shutil).
No third-party packages required.

Author : ant_survival pipeline
Date   : 2026-06-24
"""

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Dryad pre-signed URL for DATA.zip (Riskas et al. 2026).
# Note: pre-signed URLs expire after 24 h. Replace this constant if the URL
# has expired and the download fails with an HTTP 403 error.
DRYAD_URL = (
    "https://dryad-assetstore-merritt-west.s3.us-west-2.amazonaws.com/v3/401232"
    "/data/7a09a0cc-ae54-4230-881c-f1c03d63881c.zip"
    "?response-content-disposition=attachment%3B%20filename%3DDATA.zip"
    "&X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIA2KERHV5E3OITXZXC%2F20260624%2Fus-west-2%2Fs3%2Faws4_request"
    "&X-Amz-Date=20260624T135712Z"
    "&X-Amz-Expires=86400"
    "&X-Amz-SignedHeaders=host"
    "&X-Amz-Signature=b7da27146daeab5d90a7d1633221ed452220e6f540a98155525e899963fcaebf"
)

# Resolve paths relative to this script's location so the script is
# runnable from any working directory.
_HERE = Path(__file__).resolve().parent
_PAPER_ROOT = _HERE.parent           # paper/
ZIP_PATH = _PAPER_ROOT / "DATA.zip"
EXTRACT_DIR = _PAPER_ROOT / "DRYAD_DATA"

# Minimum number of files expected inside the archive after extraction.
# Used as a sanity check to detect incomplete previous extractions.
MIN_EXPECTED_FILES = 3


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _directory_is_populated(directory: Path, min_files: int = MIN_EXPECTED_FILES) -> bool:
    """Return True if *directory* exists and contains at least *min_files* files.

    Parameters
    ----------
    directory : Path
        Target directory to inspect.
    min_files : int
        Minimum number of regular files required to consider the directory
        populated.

    Returns
    -------
    bool
    """
    if not directory.is_dir():
        return False
    file_count = sum(1 for f in directory.rglob("*") if f.is_file())
    return file_count >= min_files


def _progress_hook(block_count: int, block_size: int, total_size: int) -> None:
    """Print a simple download progress indicator to stdout.

    Parameters
    ----------
    block_count : int
        Number of data blocks downloaded so far.
    block_size : int
        Size of each block in bytes.
    total_size : int
        Total file size in bytes (-1 if unknown).
    """
    downloaded = block_count * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        bar_len = 40
        filled = int(bar_len * pct / 100)
        bar = "#" * filled + "-" * (bar_len - filled)
        mb_done = downloaded / 1_048_576
        mb_total = total_size / 1_048_576
        print(
            f"\r  [{bar}] {pct:5.1f}%  {mb_done:.1f}/{mb_total:.1f} MB",
            end="",
            flush=True,
        )
    else:
        mb_done = downloaded / 1_048_576
        print(f"\r  Downloaded {mb_done:.1f} MB ...", end="", flush=True)


def download_zip(url: str, dest: Path) -> None:
    """Download a file from *url* and save it to *dest*.

    Displays a real-time progress bar. Raises ``RuntimeError`` if the HTTP
    response returns a non-200 status code (urllib raises ``URLError`` for
    most network errors automatically).

    Parameters
    ----------
    url : str
        Full URL of the file to download.
    dest : Path
        Local path where the downloaded file will be saved.
    """
    print(f"[A0] Downloading DATA.zip from Dryad ...")
    print(f"     Destination: {dest}")
    try:
        urllib.request.urlretrieve(url, dest, reporthook=_progress_hook)
        print()  # newline after progress bar
        size_mb = dest.stat().st_size / 1_048_576
        print(f"[A0] Download complete. File size: {size_mb:.1f} MB")
    except Exception as exc:
        # Clean up a partial download before re-raising.
        if dest.exists():
            dest.unlink()
        raise RuntimeError(
            f"Download failed: {exc}\n"
            "     If you see HTTP 403, the pre-signed URL has expired.\n"
            "     Please update DRYAD_URL in this script with a fresh link."
        ) from exc


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    """Extract all contents of *zip_path* into *extract_to*.

    Creates *extract_to* if it does not exist. Raises ``zipfile.BadZipFile``
    if the archive is corrupted.

    Parameters
    ----------
    zip_path : Path
        Path to the ZIP archive.
    extract_to : Path
        Directory where the contents will be extracted.
    """
    print(f"[A0] Extracting {zip_path.name} → {extract_to} ...")
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        print(f"     Archive contains {len(members)} entries.")
        zf.extractall(extract_to)
    file_count = sum(1 for f in extract_to.rglob("*") if f.is_file())
    print(f"[A0] Extraction complete. {file_count} files extracted to {extract_to}")


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------


def main() -> None:
    """Orchestrate the download and extraction of the Dryad dataset.

    Decision tree
    -------------
    1. DRYAD_DATA/ populated  → nothing to do.
    2. DATA.zip present, DRYAD_DATA/ missing or empty  → extract only.
    3. Neither present  → download, then extract.
    """
    print("=" * 60)
    print("  A0 — Download & Extract Dryad Dataset")
    print("=" * 60)

    # --- Case 1: data already extracted ---
    if _directory_is_populated(EXTRACT_DIR):
        file_count = sum(1 for f in EXTRACT_DIR.rglob("*") if f.is_file())
        print(
            f"[A0] DRYAD_DATA/ already exists and contains {file_count} files.\n"
            f"     Nothing to do. Delete '{EXTRACT_DIR}' to force re-extraction."
        )
        return

    # --- Case 2: zip already downloaded ---
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 0:
        print(
            f"[A0] DATA.zip found at {ZIP_PATH} "
            f"({ZIP_PATH.stat().st_size / 1_048_576:.1f} MB).\n"
            f"     Skipping download; proceeding to extraction."
        )
    else:
        # --- Case 3: try automatic download; on failure, guide manual install ---
        try:
            download_zip(DRYAD_URL, ZIP_PATH)
        except RuntimeError as exc:
            print(f"\n[A0] Automatic download failed: {exc}", file=sys.stderr)
            print("\n" + "=" * 60, file=sys.stderr)
            print("  MANUAL DOWNLOAD REQUIRED", file=sys.stderr)
            print("=" * 60, file=sys.stderr)
            print(
                "\n  The Dryad pre-signed URL has expired (HTTP 403).\n"
                "  Please download DATA.zip manually:\n\n"
                "  1. Open this URL in your browser:\n"
                "     https://datadryad.org/dataset/doi:10.5061/dryad.j0zpc86s4\n\n"
                "  2. Click 'Download dataset' to get DATA.zip.\n\n"
                "  3. Save the file to:\n"
                f"     {ZIP_PATH}\n\n"
                "  4. After saving, re-run this script (or re-execute the notebook\n"
                "     cell). It will detect the zip and extract automatically.\n",
                file=sys.stderr,
            )
            print("=" * 60, file=sys.stderr)
            sys.exit(1)

    extract_zip(ZIP_PATH, EXTRACT_DIR)

    print("[A0] Dataset ready.")
    print(f"     Data directory: {EXTRACT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[A0] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
