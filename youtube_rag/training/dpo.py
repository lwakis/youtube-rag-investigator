"""DPO-обучение LoRA-адаптера Qwen3-4B на построенных парах.

Требует CUDA-видеокарту; параметры рассчитаны на ~8 ГБ VRAM.
Результат сохраняется в ``lora_model/``.
"""

import os

# Обучение скачивает базовую модель, поэтому offline-режим рантайма отключён
# ещё до импорта Unsloth и huggingface_hub.
os.environ["HF_HUB_OFFLINE"] = "0"

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, PatchDPOTrainer
from trl import DPOConfig, DPOTrainer

from youtube_rag.config import DATASET_DIR, LORA_DIR, OUTPUT_DIR, TRAIN_BASE_MODEL


def main():
    PatchDPOTrainer()

    max_seq_length = 1024  # Длина контекста достаточна для текущего формата ответов
    load_in_4bit = True

    print(f"1. Загрузка базовой модели {TRAIN_BASE_MODEL}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=TRAIN_BASE_MODEL,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )

    # LoRA-адаптер обучает небольшую долю параметров, поэтому 4B-модель
    # помещается в память потребительской видеокарты.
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
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    print("2. Загрузка датасета...")
    dataset = load_dataset(
        "json",
        data_files=str(DATASET_DIR / "dpo_pairs.jsonl"),
        split="train",
    )
    print(f"Загружено {len(dataset)} пар для обучения.")

    print("3. Запуск обучения...")
    dpo_trainer = DPOTrainer(
        model=model,
        # ref_model=None: Unsloth сам создаёт замороженную копию для DPO-лосса.
        ref_model=None,
        args=DPOConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=2,
            max_steps=30,  # Небольшое число шагов для проверки пайплайна
            learning_rate=5e-5,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=str(OUTPUT_DIR),
            max_length=max_seq_length,
            max_prompt_length=256,
        ),
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    dpo_trainer.train()

    print("4. Сохранение LoRA-адаптера...")
    model.save_pretrained(str(LORA_DIR))
    tokenizer.save_pretrained(str(LORA_DIR))
    print(f"✅ Обучение завершено! Модель сохранена в папке {LORA_DIR}.")


if __name__ == "__main__":
    main()
