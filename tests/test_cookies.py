"""Тесты загрузки cookies из формата Netscape."""

from youtube_rag.utils import cookies as cookies_module


def test_loads_only_youtube_and_google_cookies(tmp_path, monkeypatch):
    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text(
        "# Netscape HTTP Cookie File\n"
        ".youtube.com\tTRUE\t/\tTRUE\t0\tPREF\tabc\n"
        "#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tsid-value\n"
        ".example.com\tTRUE\t/\tFALSE\t0\tOTHER\tvalue\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cookies_module, "COOKIES_FILE", str(cookie_file))

    assert cookies_module.load_netscape_cookies() == {
        "PREF": "abc",
        "SID": "sid-value",
    }


def test_returns_none_without_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cookies_module,
        "COOKIES_FILE",
        str(tmp_path / "missing.txt"),
    )
    assert cookies_module.load_netscape_cookies() is None
