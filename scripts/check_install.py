"""Install SureTick the way the README tells a visitor to, then open the app and use it.

    python scripts/check_install.py                       # the version on PyPI
    python scripts/check_install.py --spec dist/suretick-0.5.12-py3-none-any.whl
    python scripts/check_install.py --spec suretick==0.5.12 --wait-min 10   # right after a release

Steps (the same ones as README.md, on whatever system this runs on):
  1. make a private environment (`python -m venv`)
  2. `pip install -U <spec>` with that environment's own pip (no activation needed)
  3. run `suretick --version` and `python -m suretick --version`
  4. start `suretick serve --no-browser`, wait for /api/health, fetch the page, run one simulation
     (that starts the worker process, the step most likely to break on Windows) and read its result
Prints one line per step and exits non-zero on the first failure, with the app's own output.
CI runs this on Linux, macOS and Windows after every release and once a week, so a broken install
is found by us, not by a visitor.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def say(ok: bool, text: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)


def fail(text: str, detail: str = "") -> None:
    say(False, text)
    if detail:
        print(detail[-3000:], flush=True)
    sys.exit(1)


def run(cmd: list[str], what: str, timeout: int = 900) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        fail(what, f"$ {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return p.stdout + p.stderr


def get(url: str, timeout: float = 10) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - our own http://127.0.0.1 server
        return r.read()


def install(bin_dir: Path, spec: str, wait_min: float) -> None:
    """pip install -U, retrying while a just-published release is still reaching the index."""
    deadline = time.monotonic() + wait_min * 60
    cmd = [str(bin_dir / "pip"), "install", "-U", "--no-cache-dir", spec]
    while True:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if p.returncode == 0:
            return
        if time.monotonic() > deadline:
            fail(f"pip install -U {spec}", f"$ {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
        print("  not installable yet, trying again in 20 s...", flush=True)
        time.sleep(20)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default="suretick", help="what to install: a name, name==version, a wheel")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--wait-min", type=float, default=0, help="keep retrying the install for this long")
    ap.add_argument("--no-run", action="store_true", help="skip the simulation (just open the app)")
    a = ap.parse_args()
    a.spec = a.spec.replace("==v", "==")  # a release tag is v0.5.12, the version is 0.5.12

    windows = sys.platform.startswith("win")
    print(f"system {sys.platform}, Python {sys.version.split()[0]}", flush=True)
    tmp = tempfile.mkdtemp(prefix="suretick-check-")
    try:
        env = Path(tmp) / "suretick-env"
        bin_dir = env / ("Scripts" if windows else "bin")
        exe = ".exe" if windows else ""

        run([sys.executable, "-m", "venv", str(env)], "python -m venv suretick-env")
        say(True, "private environment created")
        install(bin_dir, a.spec, a.wait_min)
        say(True, f"pip install -U {a.spec}")

        shown = run([str(bin_dir / f"suretick{exe}"), "--version"], "suretick --version").strip()
        say(True, f"suretick --version -> {shown}")
        py = str(bin_dir / f"python{exe}")
        also = run([py, "-m", "suretick", "--version"], "python -m suretick --version").strip()
        if also != shown:
            fail(f"python -m suretick said {also!r}, not {shown!r}")
        say(True, "python -m suretick gives the same answer")

        log = Path(tmp) / "server.log"
        with log.open("w") as out:
            server = subprocess.Popen(
                [str(bin_dir / f"suretick{exe}"), "serve", "--no-browser", "--port", str(a.port)],
                stdout=out,
                stderr=subprocess.STDOUT,
                cwd=tmp,
            )
            base = f"http://127.0.0.1:{a.port}"
            try:
                for _ in range(60):
                    try:
                        health = json.loads(get(f"{base}/api/health"))
                        break
                    except (urllib.error.URLError, ConnectionError, OSError):
                        if server.poll() is not None:
                            fail("suretick serve stopped at once", log.read_text())
                        time.sleep(1)
                else:
                    fail("suretick serve did not answer within 60 s", log.read_text())
                if health.get("status") != "ok":
                    fail(f"health check said {health}", log.read_text())
                say(True, f"app is up (health: {health})")
                if b"suretick" not in get(f"{base}/").lower():
                    fail("the page did not load", log.read_text())
                get(f"{base}/data/real_index.json")
                say(True, "page and recorded data load")
                if not a.no_run:
                    run_one_simulation(base, log)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # on Windows a worker may still hold a file for a moment
    say(True, "all steps passed")


def run_one_simulation(base: str, log: Path) -> None:
    request = urllib.request.Request(f"{base}/api/run?scenario=both&seed=1", method="POST", data=b"")
    try:
        with urllib.request.urlopen(request, timeout=30) as r:  # noqa: S310
            r.read()
    except urllib.error.HTTPError as e:
        fail(f"starting a simulation ({e.code})", e.read().decode() + log.read_text())
    deadline = time.monotonic() + 600
    state = {}
    while time.monotonic() < deadline:
        state = json.loads(get(f"{base}/api/job"))
        if state.get("state") in ("done", "error"):
            break
        time.sleep(2)
    if state.get("state") != "done":
        fail(f"simulation did not finish: {state}", log.read_text())
    result = json.loads(get(f"{base}/api/result"))
    if not result:
        fail("the simulation returned nothing", log.read_text())
    say(True, "a simulation ran in the worker process and returned a result")


if __name__ == "__main__":
    main()
