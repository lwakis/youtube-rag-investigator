"""Слияние LoRA-адаптера с базовой моделью и экспорт в GGUF (q4_k_m)."""

from unsloth import FastLanguageModel

print("Загрузка обученной модели и слияние весов...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="lora_model",
    max_seq_length=2048,
    load_in_4bit=True,
)

print("Начинаем конвертацию в GGUF...")
# Unsloth сливает LoRA с базовой моделью и сохраняет квантованный GGUF
# в папку model_gguf.
model.save_pretrained_gguf("model_gguf", tokenizer, quantization_method="q4_k_m")

print("✅ Готово! Файл .gguf сохранён в папке model_gguf.")
