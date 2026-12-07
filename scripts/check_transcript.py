"""Диагностика транскриптов YouTube.

Показывает доступные дорожки субтитров и точную ошибку tubescrape, если
транскрипт получить не удалось.

Запуск из корня проекта::

    uv run python -m scripts.check_transcript W3Mm889-mGs
    uv run python -m scripts.check_transcript W3Mm889-mGs K-urpE_ckug
"""

import sys

from tubescrape import YouTube

from youtube_rag.utils.cookies import load_netscape_cookies


def check_video(youtube: YouTube, video_id: str) -> None:
    print("=" * 70)
    print(f"Видео: {video_id}")
    print("=" * 70)

    try:
        tracks = youtube.list_transcripts(video_id)
        print(f"Доступные дорожки: {len(tracks)}")
        for track in tracks:
            print(
                f"  - {track.language_code} ({track.language}), "
                f"generated={track.is_generated}, translatable={track.is_translatable}"
            )
    except Exception as error:
        print(f"[list_transcripts] {type(error).__name__}: {error}")

    try:
        transcript = youtube.get_transcript(video_id)
        print(
            f"[get_transcript] OK: language={transcript.language_code}, "
            f"generated={transcript.is_generated}, chars={len(transcript.text)}"
        )
        print(f"Начало текста:\n{transcript.text[:400]}...")
    except Exception as error:
        print(f"[get_transcript] {type(error).__name__}: {error}")


def main(video_ids: list[str] | None = None) -> None:
    video_ids = video_ids or sys.argv[1:]
    if not video_ids:
        print("Укажите хотя бы один video_id: uv run python -m scripts.check_transcript <ID>")
        return

    cookies = load_netscape_cookies()
    print(f"cookies.txt: {'найден' if cookies else 'не найден или пуст'}")

    with YouTube(cookies=cookies) as youtube:
        for video_id in video_ids:
            check_video(youtube, video_id)


if __name__ == "__main__":
    main()
