import pytest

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
        if i % 50 == 0:  # 2% of rows: ask below bid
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
