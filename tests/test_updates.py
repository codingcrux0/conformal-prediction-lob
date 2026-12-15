from suretick import __version__
from suretick.updates import UpdateNotice, newer, parse_version


def test_versions_compare_as_numbers_not_text():
    assert parse_version("0.10.0") > parse_version("0.9.0")
    assert newer("0.10.0", "0.9.9")
    assert not newer("0.3.1", "0.3.1")
    assert not newer("0.3.0", "0.3.1")


def test_unusual_versions_never_trigger_a_notice():
    for odd in ["1.0.0rc1", "", "latest", "1.0.dev3", None]:
        assert parse_version(odd) is None
        assert not newer(odd or "", "0.3.1")


def _done(notice):
    if notice.thread:
        notice.thread.join(timeout=2)
    return notice


def test_notice_reports_a_newer_release():
    notice = _done(UpdateNotice(fetch=lambda: "99.0.0", enabled=True))
    assert notice.available == "99.0.0"


def test_no_notice_when_up_to_date_offline_or_disabled(monkeypatch):
    for fetch, enabled in [(lambda: __version__, True), (lambda: None, True), (lambda: "99.0.0", False)]:
        notice = _done(UpdateNotice(fetch=fetch, enabled=enabled))
        assert notice.available is None


def test_environment_variable_turns_the_check_off(monkeypatch):
    monkeypatch.setenv("SURETICK_NO_UPDATE_CHECK", "1")
    calls = []
    notice = _done(UpdateNotice(fetch=lambda: calls.append(1) or "99.0.0"))
    assert notice.available is None and not calls


def test_the_update_command_is_right_for_each_shell():
    from suretick.updates import update_command

    assert update_command("/usr/bin/python3", windows=False) == "/usr/bin/python3 -m pip install -U suretick"
    assert update_command("/Users/a b/py", windows=False) == "'/Users/a b/py' -m pip install -U suretick"
    assert update_command(r"C:\Python312\python.exe", windows=True) == (
        r"C:\Python312\python.exe -m pip install -U suretick"
    )
    assert update_command(r"C:\Users\A B\python.exe", windows=True) == (
        r'& "C:\Users\A B\python.exe" -m pip install -U suretick'
    )
