"""Бюджеты вызовов инструментов — простой слой governance поверх графа."""

from dataclasses import dataclass


@dataclass
class GovernancePolicy:
    """Правила, которые агент не может нарушить."""
    max_total_calls: int = 6            # Максимум вызовов инструментов за вопрос
    max_index_video_calls: int = 2      # Максимум попыток индексирования
    max_search_in_video_calls: int = 3  # Максимум поисков внутри видео


def check_budget(state_messages: list, policy: GovernancePolicy) -> tuple[bool, str]:
    """Проверяет, не превысил ли агент лимиты.

    Возвращает ``(можно_ли_вызывать_дальше, причина_отказа)``.
    """
    # Считаем вызовы по всей истории: AIMessage хранит запрошенные tool_calls.
    tool_calls = []
    for m in state_messages:
        if hasattr(m, "tool_calls") and m.tool_calls:
            for call in m.tool_calls:
                tool_calls.append(call["name"])

    total = len(tool_calls)
    index_count = tool_calls.count("index_video")
    search_in_count = tool_calls.count("search_in_video")

    if total >= policy.max_total_calls:
        return False, f"Превышен общий лимит вызовов ({total}/{policy.max_total_calls}). Останови работу."

    if index_count >= policy.max_index_video_calls:
        return False, f"Превышен лимит индексации видео ({index_count}/{policy.max_index_video_calls}). Не индексируй больше, дай ответ на основе имеющегося."

    if search_in_count >= policy.max_search_in_video_calls:
        return False, f"Превышен лимит поиска по видео ({search_in_count}/{policy.max_search_in_video_calls}). Дай финальный ответ."

    return True, "OK"
