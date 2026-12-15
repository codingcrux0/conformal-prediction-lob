import socket

import pytest

from suretick import cli


@pytest.mark.parametrize(
    "argv",
    [
        ["serve", "--port", "70000"],
        ["serve", "--port", "-1"],
        ["serve", "--port", "0"],
        ["build-demo", "--jobs", "0"],
    ],
)
def test_bad_numbers_are_refused_plainly(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "error" in err and "Traceback" not in err


def test_an_unknown_host_is_one_plain_sentence(capsys):
    code = cli.main(["serve", "--host", "nonexistent.invalid", "--port", "8123", "--no-browser"])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("error: cannot start the server") and "Traceback" not in err


def test_a_directory_instead_of_a_file_is_an_error_not_a_traceback(tmp_path, capsys):
    assert cli.main(["analyze", str(tmp_path)]) == 2
    assert cli.main(["trust", str(tmp_path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_port_zero_is_not_the_default(monkeypatch):
    seen = {}
    monkeypatch.setattr("suretick.server.serve", lambda **kw: seen.update(kw))
    # 0 is refused (not turned into 8000); no port means 8000 with the fallback to the next free one
    with pytest.raises(SystemExit):
        cli.main(["serve", "--port", "0", "--no-browser"])
    assert cli.main(["serve", "--no-browser"]) == 0
    assert seen["port"] == 8000 and seen["fallback"] is True
    assert cli.main(["serve", "--port", "8765", "--no-browser"]) == 0
    assert seen["port"] == 8765 and seen["fallback"] is False


def test_a_busy_port_stops_with_a_sentence():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(SystemExit, match="already in use"):
            cli.main(["serve", "--port", str(port), "--no-browser"])
