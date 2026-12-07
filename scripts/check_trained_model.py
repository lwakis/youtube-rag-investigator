"""Проверка дообученной модели в изоляции, без LangGraph.

Модель получает текстовое описание инструментов и должна вернуть JSON
с вызовом следующего шага пайплайна.

Запуск из корня проекта: ``uv run python -m scripts.check_trained_model``.
"""

import os

# Проверка загружает базовую модель адаптера, поэтому offline-режим рантайма
# отключён ещё до импорта Unsloth и huggingface_hub.
os.environ["HF_HUB_OFFLINE"] = "0"

from unsloth import FastLanguageModel

from youtube_rag.config import LORA_DIR
from youtube_rag.rag.tools import TOOLS


def main():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(LORA_DIR),
        max_seq_length=2048,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    # Описание инструментов повторяет то, что bind_tools передаёт модели в рантайме.
    tools_desc = "\n".join(
        f"- {tool.name}: {tool.description} (аргументы: {tool.args})" for tool in TOOLS
    )
    system_prompt = f"""Ты — YouTube-исследователь.
У тебя есть инструменты:
{tools_desc}

Твой пайплайн:
1. search_videos
2. index_video
3. search_in_video
4. Ответ на русском.

Отвечай ТОЛЬКО валидным JSON с вызовом инструмента. Формат: {{"name": "имя", "args": {{...}}}}"""

    user_question = "Найди видео про Apache Kafka и сделай краткий конспект."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_question},
    ]

    # Qwen использует собственный chat template; add_generation_prompt добавляет
    # маркер начала ответа ассистента.
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")
    outputs = model.generate(input_ids=inputs, max_new_tokens=2048, use_cache=True)
    response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

    print("\n--- ОТВЕТ МОДЕЛИ ---")
    print(response.split("assistant")[-1].strip())


if __name__ == "__main__":
    main()
