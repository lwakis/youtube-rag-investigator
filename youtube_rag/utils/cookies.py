"""Загрузка cookies из файла Netscape для HTTP-клиентов YouTube."""

from pathlib import Path

from youtube_rag.config import COOKIES_FILE


def load_netscape_cookies() -> dict[str, str] | None:
    """Читает ``cookies.txt`` и возвращает cookies для youtube/google доменов.

    tubescrape принимает cookies словарём, а yt-dlp — путём к файлу. Один
    и тот же ``cookies.txt`` помогает обоим клиентам при age-gate и капче.
    """
    cookie_file = Path(COOKIES_FILE)
    if not cookie_file.is_file():
        return None

    cookies: dict[str, str] = {}
    for raw_line in cookie_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Комментарии Netscape начинаются с '#', но '#HttpOnly_' — валидная строка.
        if line.startswith("#HttpOnly_"):
            line = line.removeprefix("#HttpOnly_")
        elif line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 7:
            continue
        domain, _, _, _, _, name, value = parts[:7]
        if "youtube.com" in domain or "google.com" in domain:
            cookies[name] = value

    return cookies or None
