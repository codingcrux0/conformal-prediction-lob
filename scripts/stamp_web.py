"""Stamp one build id into the web files before they are published to GitHub Pages.

    python scripts/stamp_web.py src/suretick/web <build id>

The page (a meta tag and the ?v= on its scripts and stylesheet) and app.js carry the same id. The
page compares them and reloads itself once when a browser holds an old page with the new script,
so a deploy never leaves a visitor on a half-updated site. Run on a copy, never on the source tree.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def stamp(web: Path, build: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{7,40}", build):
        raise SystemExit(f"build id must be a commit id, got {build!r}")
    page, script = web / "index.html", web / "app.js"
    html = page.read_text()
    html, n_meta = re.subn(r'(<meta name="suretick-build" content=")dev(")', rf"\g<1>{build}\g<2>", html)
    html, n_ver = re.subn(r"\?v=dev\b", f"?v={build}", html)
    js, n_js = re.subn(r'(const BUILD = ")dev(";)', rf"\g<1>{build}\g<2>", script.read_text())
    if (n_meta, n_js) != (1, 1) or n_ver < 3:
        raise SystemExit(
            f"nothing stamped ({n_meta} meta, {n_ver} links, {n_js} script): is it already stamped?"
        )
    page.write_text(html)
    script.write_text(js)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    stamp(Path(sys.argv[1]), sys.argv[2])
