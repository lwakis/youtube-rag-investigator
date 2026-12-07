"""Помощник для безопасной работы с путями внутри каталога проекта."""

import os
from pathlib import Path

# Корневая папка, за пределы которой нельзя выходить.
WORK_DIR = Path(os.environ.get("WORK_DIR", str(Path(__file__).resolve().parent))).resolve()


def work_path(*parts) -> Path:
    """Создаёт безопасный путь внутри ``WORK_DIR``.

    Блокирует выход наружу через ``../`` и симлинки.
    """
    p = (WORK_DIR / Path(*parts)).resolve()
    try:
        # relative_to выбрасывает ValueError, если путь оказался снаружи WORK_DIR.
        p.relative_to(WORK_DIR)
    except ValueError:
        raise RuntimeError(f"🚨 ILLEGAL WRITE: Попытка выйти за пределы папки проекта: {p}")
    return p
