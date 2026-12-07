"""Слияние LoRA-адаптера с базовой моделью и экспорт в GGUF (q4_k_m)."""

import os

# Для экспорта нужна базовая модель, поэтому offline-режим рантайма отключён
# ещё до импорта Unsloth и huggingface_hub.
os.environ["HF_HUB_OFFLINE"] = "0"

from unsloth import FastLanguageModel

from youtube_rag.config import GGUF_DIR, LORA_DIR


def main():
    print("Загрузка обученной модели и слияние весов...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(LORA_DIR),
        max_seq_length=2048,
        load_in_4bit=True,
    )

    print("Начинаем конвертацию в GGUF...")
    # Unsloth сливает LoRA с базовой моделью и сохраняет квантованный GGUF
    # в папку model_gguf.
    model.save_pretrained_gguf(str(GGUF_DIR), tokenizer, quantization_method="q4_k_m")

    print(f"✅ Готово! Файл .gguf сохранён в папке {GGUF_DIR}.")


if __name__ == "__main__":
    main()
