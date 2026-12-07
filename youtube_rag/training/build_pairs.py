"""Построение DPO-пар ``chosen`` / ``rejected`` из собранных траекторий.

Хороший ответ берётся из валидной траектории, плохой — из невалидной.
Если невалидных нет, ``rejected`` строится эвристически (обрезанный ответ).
"""

import json

from youtube_rag.config import DATASET_DIR

RAW_PATH = DATASET_DIR / "trajectories_raw.jsonl"
OUT_PATH = DATASET_DIR / "dpo_pairs.jsonl"


def extract_final_answer(trajectory: list[dict]) -> str:
    """Возвращает последний текстовый ответ ассистента без tool_calls."""
    for message in reversed(trajectory):
        if message["role"] == "ai" and not message.get("tool_calls") and message.get("content"):
            return message["content"].strip()
    return ""


def main():
    if not RAW_PATH.exists():
        print(f"Файл {RAW_PATH} не найден.")
        return

    raw_records = [
        json.loads(line)
        for line in RAW_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_prompt = {}

    # Группируем роллауты по промпту: валидные станут chosen, остальные — rejected.
    for record in raw_records:
        prompt_id = record["id"]
        if prompt_id not in by_prompt:
            by_prompt[prompt_id] = {
                "prompt": record["prompt"],
                "valids": [],
                "invalids": [],
            }
        if record["valid"]:
            by_prompt[prompt_id]["valids"].append(extract_final_answer(record["trajectory"]))
        else:
            by_prompt[prompt_id]["invalids"].append(extract_final_answer(record["trajectory"]))

    pairs = []

    for data in by_prompt.values():
        prompt = data["prompt"]
        valids = [value for value in data["valids"] if value]
        invalids = [value for value in data["invalids"] if value]

        # Без валидного ответа обучающая пара невозможна.
        if not valids:
            continue

        # Самый длинный валидный ответ считается наиболее полным.
        chosen = max(valids, key=len)

        if invalids:
            rejected = invalids[0]
        else:
            # Обрезанный до первого предложения ответ учит модель не обрывать мысль.
            sentences = chosen.split(". ")
            if len(sentences) > 1:
                rejected = sentences[0] + "."
            else:
                rejected = "Я не знаю ответа на этот вопрос."

        # Одинаковые ответы не дают обучающего сигнала.
        if chosen and rejected and chosen != rejected:
            pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as output_file:
        for pair in pairs:
            output_file.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"[+] Готово! Создано {len(pairs)} пар для DPO.")
    print(f"Файл: {OUT_PATH}")


if __name__ == "__main__":
    main()
