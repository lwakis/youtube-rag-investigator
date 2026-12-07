"""Проверка, что один шаг обучения Qwen3-4B с LoRA помещается в 8 ГБ VRAM."""

import os

# Проверка обучения скачивает базовую модель, поэтому offline-режим рантайма
# отключён ещё до импорта Unsloth и huggingface_hub.
os.environ["HF_HUB_OFFLINE"] = "0"

import torch
from unsloth import FastLanguageModel

from youtube_rag.config import TRAIN_BASE_MODEL


def main():
    max_seq_length = 512  # Размер контекста, подобранный под 8 ГБ VRAM
    dtype = None          # Автоопределение (bfloat16 при поддержке)
    load_in_4bit = True

    print(f"Загрузка модели {TRAIN_BASE_MODEL} (4-bit)...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=TRAIN_BASE_MODEL,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )

    print("Применение LoRA адаптеров...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        use_gradient_checkpointing="unsloth",  # Снижает расход VRAM
        random_state=3407,
    )

    print("Подготовка тестовых данных...")
    text = "Вопрос: Что такое AI-агент? Ответ: Это LLM, которая использует инструменты."
    inputs = tokenizer([text], return_tensors="pt").to("cuda")

    print("Запуск forward pass и backward pass (обучение)...")
    outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss
    loss.backward()

    vram_used = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print("\n✅ УСПЕХ! Один шаг обучения прошел.")
    print(f"Использовано VRAM: {vram_used:.2f} GB из 8.00 GB")
    print(f"Loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
