"""Построение DPO-пар ``chosen`` / ``rejected`` из собранных траекторий.

Хороший ответ берётся из валидной траектории, плохой — из невалидной.
Если невалидных нет, ``rejected`` строится эвристически (обрезанный ответ).
"""

import json
from pathlib import Path

DATASET_DIR = Path("dataset")
RAW_PATH = DATASET_DIR / "trajectories_raw.jsonl"
OUT_PATH = DATASET_DIR / "dpo_pairs.jsonl"


def extract_final_answer(trajectory: list[dict]) -> str:
    """Возвращает последний текстовый ответ ассистента без tool_calls."""
    for msg in reversed(trajectory):
        if msg["role"] == "ai" and not msg.get("tool_calls") and msg.get("content"):
            return msg["content"].strip()
    return ""


def main():
    if not RAW_PATH.exists():
        print(f"Файл {RAW_PATH} не найден.")
        return

    raw_records = [json.loads(l) for l in RAW_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_prompt = {}

    # Группируем роллауты по промпту: валидные станут chosen, остальные — rejected.
    for r in raw_records:
        pid = r["id"]
        if pid not in by_prompt:
            by_prompt[pid] = {"prompt": r["prompt"], "valids": [], "invalids": []}
        if r["valid"]:
            by_prompt[pid]["valids"].append(extract_final_answer(r["trajectory"]))
        else:
            by_prompt[pid]["invalids"].append(extract_final_answer(r["trajectory"]))

    pairs = []

    for pid, data in by_prompt.items():
        prompt = data["prompt"]
        valids = [v for v in data["valids"] if v]
        invalids = [v for v in data["invalids"] if v]

        # Без валидного ответа обучающая пара невозможна.
        if not valids:
            continue

        # Самый длинный валидный ответ считается наиболее полным.
        chosen = max(valids, key=len)

        if invalids:
            rejected = invalids[0]
        else:
            # Обрезанный до первого предложения ответ учит модель не обрывать мысль.
            sentences = chosen.split('. ')
            if len(sentences) > 1:
                rejected = sentences[0] + "."
            else:
                rejected = "Я не знаю ответа на этот вопрос."

        # Одинаковые ответы не дают обучающего сигнала.
        if chosen and rejected and chosen != rejected:
            pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"[+] Готово! Создано {len(pairs)} пар для DPO.")
    print(f"Файл: {OUT_PATH}")


if __name__ == "__main__":
    main()
