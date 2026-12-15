"""Tell the person running the app when a newer release is on PyPI.

One request to PyPI's public JSON page, made once in the background when the app starts. It sends
nothing about the user or their data, never blocks the app, and any failure (offline, slow, an
unexpected reply) just means no notice. ``SURETICK_NO_UPDATE_CHECK=1`` turns it off.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import threading
import urllib.request

from . import __version__

URL = "https://pypi.org/pypi/suretick/json"


def parse_version(text: str) -> tuple[int, ...] | None:
    """'0.3.2' -> (0, 3, 2). Pre-releases and anything unusual give None, so they never trigger a notice."""
    return tuple(int(p) for p in text.split(".")) if re.fullmatch(r"\d+(\.\d+)*", text or "") else None


def newer(latest: str, current: str = __version__) -> bool:
    a, b = parse_version(latest), parse_version(current)
    return a is not None and b is not None and a > b


def update_command(python: str | None = None, windows: bool | None = None) -> str:
    """The line that upgrades this install, written for the shell the person is using. The Python that runs
    the app is asked to upgrade the package, so it is right whatever is on PATH. PowerShell needs ``&`` in
    front of a quoted program and Command Prompt rejects it, so a path without spaces (the usual one) is
    left bare."""
    python = python or sys.executable
    windows = os.name == "nt" if windows is None else windows
    if windows:
        program = f'& "{python}"' if " " in python else python
    else:
        program = shlex.quote(python)
    return f"{program} -m pip install -U suretick"


def fetch_latest(timeout: float = 3.0) -> str | None:
    try:
        with urllib.request.urlopen(URL, timeout=timeout) as r:  # noqa: S310 (fixed https URL)
            version = json.load(r)["info"]["version"]
    except Exception:
        return None
    return version if isinstance(version, str) else None


class UpdateNotice:
    """Starts the check in a thread; ``available`` is the newer version once known, else None."""

    def __init__(self, fetch=fetch_latest, enabled: bool | None = None):
        self.available: str | None = None
        self.thread: threading.Thread | None = None
        if enabled is None:
            enabled = not os.environ.get("SURETICK_NO_UPDATE_CHECK")
        self._fetch = fetch
        if enabled:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self) -> None:
        latest = self._fetch()
        if latest and newer(latest):
            self.available = latest
