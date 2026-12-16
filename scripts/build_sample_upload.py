"""Rebuild the saved example result of the "Your data" page.

The page shows it at once (no waiting, and also on the hosted page where nothing can be uploaded). It is the
analysis of the sample CSV that the app offers to download. Run this again whenever the analysis changes:

    python scripts/build_sample_upload.py
"""

from __future__ import annotations

import json
from pathlib import Path

from suretick.analyze import analyze_csv, sample_csv

OUT = Path(__file__).resolve().parents[1] / "src" / "suretick" / "web" / "data" / "upload_example.json"

if __name__ == "__main__":
    result = analyze_csv(sample_csv().encode())
    result["title"] = "Example: the sample order book"
    OUT.write_text(json.dumps(result, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
