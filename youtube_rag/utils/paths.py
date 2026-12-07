"""Помощник для безопасной работы с путями внутри каталога проекта."""

import os
from pathlib import Path

from youtube_rag.config import PROJECT_ROOT

# Корневая папка, за пределы которой нельзя выходить.
WORK_DIR = Path(os.environ.get("WORK_DIR", str(PROJECT_ROOT))).resolve()


def work_path(*parts) -> Path:
    """Создаёт безопасный путь внутри ``WORK_DIR``.

    Блокирует выход наружу через ``../`` и симлинки.
    """
    path = (WORK_DIR / Path(*parts)).resolve()
    try:
        # relative_to выбрасывает ValueError, если путь оказался снаружи WORK_DIR.
        path.relative_to(WORK_DIR)
    except ValueError:
        raise RuntimeError(
            f"🚨 ILLEGAL WRITE: Попытка выйти за пределы папки проекта: {path}"
        )
    return path
