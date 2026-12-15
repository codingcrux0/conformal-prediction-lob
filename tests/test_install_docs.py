"""The install commands people copy from the README and the site must be the ones that work.

`scripts/check_install.py` runs them on Linux, macOS and Windows in CI; these tests keep the written
copies in step with each other and with the package, so a change to one place cannot leave a stale one.
"""

import re
import subprocess
import sys
from pathlib import Path

from suretick import __version__
from suretick.demo import WEB_DIR

ROOT = Path(__file__).parents[1]
UNIX = [
    "python3 -m venv suretick-env",
    "suretick-env/bin/pip install -U suretick",
    "suretick-env/bin/suretick serve",
]
WINDOWS = [
    "cd $HOME",
    "py -3 -m venv suretick-env",
    "suretick-env\\Scripts\\pip install -U suretick",
    "suretick-env\\Scripts\\suretick serve",
]
REQUIRES = re.search(r'^requires-python = "(>=[\d.]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)


def test_readme_and_site_give_the_same_commands_for_every_system():
    readme = (ROOT / "README.md").read_text()
    page = (WEB_DIR / "index.html").read_text()
    for lines in (UNIX, WINDOWS):
        assert "\n".join(lines) in readme
        assert "\n".join(lines) in page  # the How page's install box
    live, data = (page[page.index(f'id="{k}"') :][:1600] for k in ("liveOffline", "dataOffline"))
    for box in (live, data):  # the "needs the app on your computer" boxes
        assert UNIX[0] in box and UNIX[1] in box and WINDOWS[1] in box and WINDOWS[2] in box


def test_the_app_script_offers_the_same_lines_for_windows_and_the_rest():
    js = (WEB_DIR / "app.js").read_text()
    for lines in (UNIX, WINDOWS):
        assert "\\n".join(line.replace("\\", "\\\\") for line in lines) in js


def test_no_install_text_asks_for_an_activation_step_or_a_bare_pip():
    texts = [(ROOT / "README.md").read_text(), (WEB_DIR / "index.html").read_text()]
    for text in texts:
        assert "suretick-env/bin/activate" not in text and "suretick-env\\Scripts\\activate" not in text
        assert not re.search(
            r"^pip install -U suretick", text, re.M
        )  # a bare `pip` is not found outside an environment


def test_the_written_python_requirement_is_the_one_pip_enforces():
    minimum = REQUIRES.removeprefix(">=")
    for text in ((ROOT / "README.md").read_text(), (WEB_DIR / "index.html").read_text()):
        assert f"Python {minimum} or newer" in text


def test_python_dash_m_suretick_works_without_the_command_on_the_path():
    out = subprocess.run([sys.executable, "-m", "suretick", "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == f"suretick {__version__}"


def test_the_source_uses_nothing_that_needs_python_3_10():
    """The package claims Python 3.9: no zip(strict=), match statements or other 3.10-only calls."""
    assert REQUIRES == ">=3.9"
    offenders = [
        f"{path.relative_to(ROOT)}:{n}"
        for path in (ROOT / "src").rglob("*.py")
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if re.search(r"strict=|^\s*match \S.*:$|\bpairwise\(", line)
    ]
    assert not offenders, offenders
