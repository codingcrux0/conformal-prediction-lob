import io

import numpy as np
import pandas as pd
import pytest

from suretick.cli import main
from suretick.forecasts import ForecastError, analyze_forecasts, decisions_csv, read_forecasts


def fake_csv(n=9000, flip_from=5000, seed=0, with_econ=True):
    """A calibrated fake model whose forecasts turn bad (up<->down) from ``flip_from``."""
    rng = np.random.default_rng(seed)
    guess = rng.integers(0, 3, n)
    conf = rng.uniform(0.5, 0.9, n)
    y = np.where(rng.random(n) < conf, guess, (guess + rng.integers(1, 3, n)) % 3)
    y = np.where(np.arange(n) >= flip_from, np.array([2, 1, 0])[y], y)
    probs = np.tile(((1 - conf) / 2)[:, None], (1, 3))
    probs[np.arange(n), guess] = conf
    df = pd.DataFrame(probs, columns=["p_down", "p_flat", "p_up"])
    df["y"] = y
    if with_econ:  # an up move earns one tick for the side that was pulled, a down move too
        df["move_ticks"] = np.where(y == 2, 1.0, np.where(y == 0, -1.0, 0.0))
        df["half_spread_ticks"] = 0.1
    return df


def to_bytes(df):
    return df.to_csv(index=False).encode()


def test_reads_numbers_and_names_and_allows_unknown_tail():
    df = fake_csv(n=3200, with_econ=False)
    df["y"] = df["y"].map({0: "Down", 1: "flat", 2: "UP"})
    df.loc[df.index[-5:], "y"] = ""
    probs, y, econ = read_forecasts(to_bytes(df))
    assert probs.shape == (3200, 3) and econ is None
    assert (y[-5:] == -1).all() and (y[:-5] >= 0).all()


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.drop(columns=["p_up"]), "missing columns"),
        (lambda d: d.assign(p_up=d["p_up"] * 2), "add up to 1"),
        (lambda d: d.assign(p_up=np.nan), "empty or not numbers"),
        (lambda d: d.assign(y=d["y"].where(d.index != 100, np.nan)), "gaps"),
        (lambda d: d.assign(y=d["y"] + 5), "0, 1, 2"),
        (lambda d: d.iloc[:500], "too few rows"),
    ],
)
def test_bad_files_are_refused_in_plain_words(mutate, message):
    with pytest.raises(ForecastError, match=message):
        read_forecasts(to_bytes(mutate(fake_csv(n=3200))))


def test_a_broken_model_is_stood_down_and_the_report_says_so():
    probs, y, econ = read_forecasts(to_bytes(fake_csv()))
    report = analyze_forecasts(probs, y, econ)
    assert report["calibration_rows"] == int(0.25 * 9000)
    kinds = [e["type"] for e in report["events"]]
    assert "stand_down" in kinds
    assert 5000 <= next(e["row"] for e in report["events"] if e["type"] == "stand_down") < 6500
    ways = report["ways"]
    assert ways["trust_layer"]["value"] > ways["commit_rule"]["value"] > ways["every_forecast"]["value"]
    assert ways["trust_layer"]["hit_rate"] > 0.6
    shares = report["healthy_share"] + report["stand_down_share"] + report["remapped_share"]
    assert shares == pytest.approx(1.0)
    rows = decisions_csv(report).strip().splitlines()
    assert rows[0] == "row,action,state,side,stress" and len(rows) == 1 + report["decided_rows"]


def test_without_economics_the_report_still_works():
    probs, y, econ = read_forecasts(to_bytes(fake_csv(with_econ=False)))
    report = analyze_forecasts(probs, y, econ, adapt=False)
    assert not report["has_value"] and report["ways"]["trust_layer"]["value"] is None
    assert report["remapped_share"] == 0


def test_settings_are_checked():
    probs, y, _ = read_forecasts(to_bytes(fake_csv(with_econ=False)))
    with pytest.raises(ForecastError, match="calibration share"):
        analyze_forecasts(probs, y, calibration=0.95)
    with pytest.raises(ForecastError, match="horizon"):
        analyze_forecasts(probs, y, horizon=0)


def test_command_line_prints_a_report_and_exits_cleanly(tmp_path, capsys):
    path = tmp_path / "f.csv"
    path.write_bytes(to_bytes(fake_csv()))
    out = tmp_path / "d.csv"
    assert main(["trust", str(path), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "trust layer" in text and "stood down" in text and out.exists()
    assert main(["trust", str(tmp_path / "missing.csv")]) == 2
    assert "error" in capsys.readouterr().err
    path.write_text("a,b\n1,2\n")
    assert main(["trust", str(path)]) == 2
    assert "missing columns" in capsys.readouterr().err


def test_sample_file_round_trips(tmp_path):
    from suretick.forecasts import sample_csv

    probs, y, econ = read_forecasts(io.BytesIO(sample_csv().encode()).getvalue())
    assert econ is not None and len(y) > 15_000
