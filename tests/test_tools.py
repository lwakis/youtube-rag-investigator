"""Тесты eval-фикстур в инструментах: без сети, LLM и Chroma."""

from youtube_rag.rag import tools


VIDEO_ID = "evalKub0001"


class FakeStore:
    """Минимальная заглушка Chroma для проверки index_video."""

    def __init__(self, existing: bool = False):
        self.existing = existing
        self.added: list[tuple[list[str], list[dict], list[str]]] = []
        self.deleted = False

    def get(self, where):
        return {"ids": ["old"] if self.existing else []}

    def delete(self, where):
        self.deleted = True

    def add_texts(self, texts, metadatas, ids):
        self.added.append((texts, metadatas, ids))


def test_fixture_replaces_youtube_search():
    tools.set_fixture(VIDEO_ID, "Kubernetes — оркестратор контейнеров.", title="Kubernetes")
    try:
        result = tools.search_videos.invoke({"query": "Kubernetes"})
    finally:
        tools.clear_fixture()

    assert VIDEO_ID in result
    assert "Kubernetes" in result


def test_clear_fixture_returns_to_normal_mode():
    tools.set_fixture(VIDEO_ID, "текст")

    tools.clear_fixture()

    assert tools.fixture_video_ids() == ()


def test_fixture_index_does_not_download_transcript(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(tools, "get_vectorstore", lambda: store)

    def fail(video_id):
        raise AssertionError("фикстура не должна скачивать транскрипт")

    monkeypatch.setattr(tools, "_download_subtitles", fail)
    tools.set_fixture(VIDEO_ID, "Kubernetes " * 300, title="Kubernetes")
    try:
        result = tools.index_video.invoke({"video_id": VIDEO_ID})
    finally:
        tools.clear_fixture()

    assert "Успех" in result
    assert store.added
    assert all(meta["video_id"] == VIDEO_ID for _, metas, _ in store.added for meta in metas)


def test_fixture_reindex_deletes_stale_chunks(monkeypatch):
    store = FakeStore(existing=True)
    monkeypatch.setattr(tools, "get_vectorstore", lambda: store)
    monkeypatch.setattr(tools, "_download_subtitles", lambda video_id: "не должен вызываться")
    tools.set_fixture(VIDEO_ID, "Kubernetes " * 100, title="Kubernetes")
    try:
        result = tools.index_video.invoke({"video_id": VIDEO_ID})
    finally:
        tools.clear_fixture()

    assert "Успех" in result
    assert store.deleted


def test_fixture_empty_search_returns_nothing():
    tools.set_fixtures([], mode="empty")
    try:
        result = tools.search_videos.invoke({"query": "zzzzzzzzzzz"})
    finally:
        tools.clear_fixture()

    assert result == "Видео не найдены."


def test_fixture_error_unavailable_and_unknown_do_not_touch_network(monkeypatch):
    def fail():
        raise AssertionError("фикстура не должна открывать Chroma")

    def fail_download(video_id):
        raise AssertionError("фикстура не должна скачивать транскрипт")

    monkeypatch.setattr(tools, "get_vectorstore", fail)
    monkeypatch.setattr(tools, "_download_subtitles", fail_download)
    tools.set_fixtures(
        [
            {
                "video_id": VIDEO_ID,
                "mode": "error",
                "error": "RequestError: 429 Too Many Requests",
            },
            {"video_id": "evalUnav001", "mode": "unavailable"},
        ],
        mode="ok",
    )
    try:
        error = tools.index_video.invoke({"video_id": VIDEO_ID})
        unavailable = tools.index_video.invoke({"video_id": "evalUnav001"})
        unknown = tools.index_video.invoke({"video_id": "evalOther01"})
    finally:
        tools.clear_fixture()

    assert "Ошибка получения транскрипта" in error
    assert "429" in error
    assert unavailable == "Транскрипт недоступен."
    assert unknown == "Транскрипт недоступен."


def test_fixture_multiple_videos_are_listed_and_indexed(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(tools, "get_vectorstore", lambda: store)
    monkeypatch.setattr(
        tools,
        "_download_subtitles",
        lambda video_id: (_ for _ in ()).throw(AssertionError("сеть не нужна")),
    )
    tools.set_fixtures(
        [
            {
                "video_id": "evalPg00001",
                "title": "PostgreSQL",
                "transcript": "PostgreSQL " * 100,
            },
            {
                "video_id": "evalMongo01",
                "title": "MongoDB",
                "transcript": "MongoDB " * 100,
            },
        ],
        mode="ok",
    )
    try:
        found = tools.search_videos.invoke({"query": "базы данных"})
        first = tools.index_video.invoke({"video_id": "evalPg00001"})
        second = tools.index_video.invoke({"video_id": "evalMongo01"})
    finally:
        tools.clear_fixture()

    assert "evalPg00001" in found and "evalMongo01" in found
    assert "Успех" in first and "Успех" in second
    video_ids = {
        meta["video_id"] for _, metas, _ in store.added for meta in metas
    }
    assert video_ids == {"evalPg00001", "evalMongo01"}
