"""Сравнение бесплатных библиотек для получения YouTube-транскриптов.

Вспомогательный скрипт для выбора источника субтитров. Его зависимости
не входят в основной набор: установите нужную библиотеку вручную, если
хотите повторить сравнение.

Запуск из корня проекта: ``uv run python -m scripts.compare_transcript_libs``.
"""

import asyncio
import time

VIDEO_ID = "dQw4w9WgXcQ"


def print_separator(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def test_yttranscript_mcp():
    print_separator("ТЕСТ 1: yttranscript-mcp")
    try:
        from ytt import get_transcript

        start = time.time()
        result = asyncio.run(get_transcript(VIDEO_ID, output_format="clean"))
        elapsed = time.time() - start
        if result and result.content:
            print(f"[✅] УСПЕХ за {elapsed:.1f} сек. Длина: {len(result.content)} симв.")
            print(f"     Первые 200 символов:\n{result.content[:200]}...")
            return True
        print(f"[❌] Пустой результат за {elapsed:.1f} сек.")
        return False
    except Exception as error:
        print(f"[❌] Ошибка: {type(error).__name__}: {error}")
        return False


def test_tubescrape():
    print_separator("ТЕСТ 2: tubescrape")
    try:
        from tubescrape import YouTube

        start = time.time()
        with YouTube() as youtube:
            transcript = youtube.get_transcript(VIDEO_ID)
            elapsed = time.time() - start
            if transcript and transcript.text:
                print(f"[✅] УСПЕХ за {elapsed:.1f} сек. Длина: {len(transcript.text)} симв.")
                print(f"     Первые 200 символов:\n{transcript.text[:200]}...")
                return True
            print(f"[❌] Пустой результат за {elapsed:.1f} сек.")
            return False
    except Exception as error:
        print(f"[❌] Ошибка: {type(error).__name__}: {error}")
        return False


def test_u_transcript_max():
    print_separator("ТЕСТ 3: u-transcript-max")
    try:
        from u_transcript_max import UTranskript

        start = time.time()
        transcript_client = UTranskript()
        transcript = transcript_client.get_transcript(VIDEO_ID, language="en")
        elapsed = time.time() - start
        if transcript:
            print(f"[✅] УСПЕХ за {elapsed:.1f} сек. Длина: {len(transcript)} симв.")
            print(f"     Первые 200 символов:\n{transcript[:200]}...")
            return True
        print(f"[❌] Пустой результат за {elapsed:.1f} сек.")
        return False
    except Exception as error:
        print(f"[❌] Ошибка: {type(error).__name__}: {error}")
        return False


def test_ytscrape():
    print_separator("ТЕСТ 4: ytscrape")
    try:
        from ytscrape import YTScrape

        start = time.time()
        scraper = YTScrape()
        transcript = scraper.transcript(VIDEO_ID)
        elapsed = time.time() - start
        if transcript:
            print(f"[✅] УСПЕХ за {elapsed:.1f} сек. Длина: {len(transcript)} симв.")
            print(f"     Первые 200 символов:\n{transcript[:200]}...")
            return True
        print(f"[❌] Пустой результат за {elapsed:.1f} сек.")
        return False
    except Exception as error:
        print(f"[❌] Ошибка: {type(error).__name__}: {error}")
        return False


def test_youtube_transcript_api():
    print_separator("ТЕСТ 5: youtube-transcript-api")
    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        start = time.time()
        transcript = YouTubeTranscriptApi.get_transcript(VIDEO_ID, languages=["en"])
        elapsed = time.time() - start
        text = " ".join([item["text"] for item in transcript])
        if text:
            print(f"[✅] УСПЕХ за {elapsed:.1f} сек. Длина: {len(text)} симв.")
            print(f"     Первые 200 символов:\n{text[:200]}...")
            return True
        print(f"[❌] Пустой результат за {elapsed:.1f} сек.")
        return False
    except Exception as error:
        print(f"[❌] Ошибка: {type(error).__name__}: {error}")
        return False


async def main():
    print(f"Тестирование бесплатных библиотек для видео: {VIDEO_ID}")
    results = {
        "yttranscript-mcp": test_yttranscript_mcp(),
        "tubescrape": test_tubescrape(),
        "u-transcript-max": test_u_transcript_max(),
        "ytscrape": test_ytscrape(),
        "youtube-transcript-api": test_youtube_transcript_api(),
    }

    print_separator("ИТОГ")
    for library, ok in results.items():
        print(f"{library:25} : {'✅ РАБОТАЕТ' if ok else '❌ НЕ РАБОТАЕТ'}")


if __name__ == "__main__":
    asyncio.run(main())
