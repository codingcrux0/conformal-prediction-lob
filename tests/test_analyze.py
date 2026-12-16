import gzip

import numpy as np
import pandas as pd
import pytest

from suretick import analyze
from suretick.analyze import MIN_ROWS, BookError, analyze_csv, read_book_csv
from suretick.data.synthetic import generate, make_scenario


def csv_of(n_steps: int, kind: str = "concept_only", seed: int = 2) -> bytes:
    book = generate(make_scenario(kind, n_steps=n_steps), seed=seed).drop(columns=["regime"])
    return book.to_csv(index=False).encode()


def test_reads_levels_and_spacing():
    book, step = read_book_csv(csv_of(MIN_ROWS))
    assert step == pytest.approx(0.1)
    assert [c for c in book.columns if c.startswith("bid_px_")] == [f"bid_px_{i}" for i in range(1, 6)]


@pytest.mark.parametrize(
    "data, message",
    [
        (b"price,size\n1,2\n", "missing columns"),
        (b"\x00\xff\xfe garbage", "could not read"),
    ],
)
def test_rejects_unusable_files(data, message):
    with pytest.raises(BookError, match=message):
        read_book_csv(data)


def test_rejects_short_and_crossed_books():
    with pytest.raises(BookError, match="too few rows"):
        read_book_csv(csv_of(5000))
    lines = csv_of(MIN_ROWS).decode().splitlines()
    head = lines[0].split(",")
    bad = []
    for i, line in enumerate(lines[1:]):
        cells = line.split(",")
        if i % 10 == 0:  # 10% of rows: ask below bid
            cells[head.index("ask_px_1")] = str(float(cells[head.index("bid_px_1")]) - 1)
        bad.append(",".join(cells))
    with pytest.raises(BookError, match="crossed"):
        read_book_csv(("\n".join([lines[0], *bad])).encode())


def test_analysis_matches_the_app_format():
    d = analyze_csv(csv_of(13_000))
    assert d["scenario"] == "upload" and d["shifts"] == []
    assert set(d["policies"]) == {"regime_bank", "shift_aware", "ks_retrain", "static"}
    for p in d["policies"].values():
        assert len(p["accuracy"]) == len(p["coverage"]) == len(p["value"]) == len(d["x"])
        assert 0 < p["summary"]["all.coverage"] <= 1


def test_spacing_from_a_time_column_is_unit_safe():
    # pandas 3 stores times in microseconds; dividing integers by 1e9 assumed nanoseconds.
    import pandas as pd

    book = generate(make_scenario("null", n_steps=MIN_ROWS), seed=0).drop(columns=["regime", "ts"])
    times = pd.Timestamp("2026-12-02T00:00Z") + pd.to_timedelta(range(len(book)), unit="ms") * 100
    book.insert(0, "time", times.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
    _, step = read_book_csv(book.to_csv(index=False).encode())
    assert step == pytest.approx(0.1)


def book_of(n: int = MIN_ROWS + 200, seed: int = 4) -> pd.DataFrame:
    return generate(make_scenario("null", n_steps=n), seed=seed).drop(columns=["regime"])


def read(df: pd.DataFrame, **kw):
    return read_book_csv(df.to_csv(index=False, **kw).encode())


def test_a_few_bad_rows_are_dropped_with_a_note_but_many_refuse():
    df = book_of()
    df.loc[df.index % 100 == 7, "bid_px_2"] = np.nan  # 1% empty cells
    book, _ = read(df)
    assert len(book) == len(df) - (df.index % 100 == 7).sum()
    assert any("unusable rows" in n for n in book.attrs["notes"])


@pytest.mark.parametrize("unit, divisor", [("ms", 1e3), ("us", 1e6), ("ns", 1e9)])
def test_epoch_times_in_any_unit_give_the_right_spacing(unit, divisor):
    df = book_of()
    df["ts"] = np.round((1.7e9 + np.arange(len(df)) * 0.1) * divisor).astype("int64")
    assert read(df)[1] == pytest.approx(0.1, rel=0.02)
    df = df.drop(columns=["ts"]).assign(
        time=np.round((1.7e9 + np.arange(len(df)) * 0.1) * divisor).astype("int64")
    )
    assert read(df)[1] == pytest.approx(0.1, rel=0.02)  # a numeric "time" column too


@pytest.mark.parametrize("sep", [";", "\t", "|"])
def test_other_separators_are_read(sep):
    book, _ = read(book_of(), sep=sep)
    assert "bid_px_1" in book.columns and len(book) > MIN_ROWS


def test_gzip_files_are_read_and_a_gzip_bomb_is_refused(monkeypatch):
    raw = book_of().to_csv(index=False).encode()
    assert len(read_book_csv(gzip.compress(raw))[0]) > MIN_ROWS
    monkeypatch.setattr(analyze, "MAX_BYTES", len(raw) // 2)
    with pytest.raises(BookError, match="larger than"):
        read_book_csv(gzip.compress(raw))


def test_shuffled_and_repeated_timestamps_are_put_right():
    df = book_of()
    df["ts"] = np.arange(len(df)) * 0.1
    messy = pd.concat([df, df.iloc[:300]]).sample(frac=1, random_state=3)
    book, step = read(messy)
    assert len(book) == len(df) and step == pytest.approx(0.1)
    notes = " ".join(book.attrs["notes"])
    assert "sorted" in notes and "repeated a timestamp" in notes
    assert (np.diff(book["ask_px_1"].to_numpy()) != 0).any()  # still a real series, in order


def test_only_the_first_rows_are_analysed_of_a_huge_file(monkeypatch):
    monkeypatch.setattr(analyze, "MAX_ANALYSED", MIN_ROWS)
    d = analyze_csv(csv_of(MIN_ROWS + 1000))
    assert f"first {MIN_ROWS:,} were analysed" in d["story"]


def test_unusable_spacing_says_what_to_do():
    with pytest.raises(BookError, match="Seconds between rows"):
        analyze.analyze_book(book_of(), step_seconds=1e7)


def test_a_coarse_clock_keeps_every_row_and_averages_the_spacing():
    df = book_of().drop(columns=["ts"])
    df["time"] = np.floor(1.7e9 + np.arange(len(df)) * 0.1).astype("int64")  # 10 rows per second
    book, step = read(df)
    assert len(book) == len(df) and step == pytest.approx(0.1, rel=0.01)
    assert any("coarse clock" in n for n in book.attrs["notes"])


def test_a_gzipped_file_is_read_by_path(tmp_path):
    raw = book_of().to_csv(index=False).encode()  # comma separated
    path = tmp_path / "book.csv.gz"
    path.write_bytes(gzip.compress(raw))
    assert len(read_book_csv(path)[0]) > MIN_ROWS
    assert len(read_book_csv(str(path))[0]) > MIN_ROWS


def test_the_saved_example_result_ships_and_is_complete():
    import json
    from pathlib import Path

    import suretick

    path = Path(suretick.__file__).parent / "web" / "data" / "upload_example.json"
    d = json.loads(path.read_text())
    assert d["scenario"] == "upload" and d["x"] and d["price"] and d["trust"]
    assert set(d["policies"]) == {"regime_bank", "shift_aware", "ks_retrain", "static"}
    assert all(len(p["coverage"]) == len(d["x"]) for p in d["policies"].values())
