"""Pydantic-схемы, задающие контракт финального ответа агента."""

from pydantic import BaseModel, Field


class FinalAnswer(BaseModel):
    """Строгий контракт для финального ответа агента."""

    summary: str = Field(
        description="Подробный ответ на вопрос пользователя на русском языке (минимум 50 символов)."
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Список ID видео (например, ['x6gooMieQq0']), на основе которых был сделан вывод.",
    )
