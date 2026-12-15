import subprocess
import sys

import numpy as np

from suretick.stream import StreamConfig, bank_pick


def test_bank_pick_uses_the_newest_rows_when_the_columns_are_not_whole_blocks():
    cfg = StreamConfig()
    assert cfg.bank_batch == 30
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 1, 610)  # 20 whole blocks and 10 spare rows
    better = base - 0.15 + rng.normal(0, 0.05, 610)
    assert bank_pick(np.vstack([base, better]), 0, cfg) == 1  # used to fail with a broadcasting error
    # The 10 spare rows are the oldest ones: only the newest 600 count. Make the old 10 hugely in favour of
    # model 0 and the rest as before; the pick must not change.
    better[:10] += 50
    assert bank_pick(np.vstack([base, better]), 0, cfg) == 1


def test_python_dash_m_exits_with_the_command_status():
    r = subprocess.run(
        [sys.executable, "-m", "suretick", "serve", "--call-target", "0.99"], capture_output=True, timeout=60
    )
    assert r.returncode == 2 and b"call-target" in r.stderr
