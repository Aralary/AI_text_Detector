import os
import json
import requests

DATASET_PATH = "./hc3_dataset"
BASE_URL = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main"

# Реальные файлы датасета HC3
HC3_FILES = {
    "open_qa":     "open_qa.jsonl",
    "medicine":    "medicine.jsonl",
    "finance":     "finance.jsonl",
    "reddit_eli5": "reddit_eli5.jsonl",
    "wiki_csai":   "wiki_csai.jsonl",
}


def download_file(url: str, save_path: str):
    """Скачивает файл по URL и сохраняет локально."""
    print(f"  Скачиваю: {os.path.basename(save_path)}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(save_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"  Готово: {os.path.basename(save_path)}")


def load_jsonl(filepath: str) -> tuple:
    """Читает один .jsonl файл, возвращает (тексты, метки)."""
    texts, labels = [], []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            for answer in item.get("human_answers", []):
                if answer and answer.strip():
                    texts.append(answer.strip())
                    labels.append(0)
            for answer in item.get("chatgpt_answers", []):
                if answer and answer.strip():
                    texts.append(answer.strip())
                    labels.append(1)
    return texts, labels


def load_hc3(subset: str = "all") -> tuple:
    """
    Загружает датасет HC3. Если файлы уже скачаны — берёт локально,
    иначе скачивает с HuggingFace и сохраняет.

    subset: "all" — все домены, либо один из:
            "open_qa", "medicine", "finance",
            "reddit_eli5", "wiki_csai"

    Возвращает: (тексты, метки), где 0 — человек, 1 — ChatGPT
    """
    os.makedirs(DATASET_PATH, exist_ok=True)

    # Определяем список файлов для загрузки
    if subset == "all":
        files_to_load = HC3_FILES
    elif subset in HC3_FILES:
        files_to_load = {subset: HC3_FILES[subset]}
    else:
        raise ValueError(
            f"Неизвестный subset: '{subset}'.\n"
            f"Доступные значения: all, {', '.join(HC3_FILES.keys())}"
        )

    all_texts, all_labels = [], []

    for name, filename in files_to_load.items():
        local_path = os.path.join(DATASET_PATH, filename)

        if not os.path.exists(local_path):
            print(f"[{name}] Файл не найден локально. Скачиваю...")
            download_file(f"{BASE_URL}/{filename}", local_path)
        else:
            print(f"[{name}] Файл найден локально. Пропускаю скачивание.")

        texts, labels = load_jsonl(local_path)
        all_texts.extend(texts)
        all_labels.extend(labels)
        print(f"  → загружено {len(texts)} текстов "
              f"(человек: {labels.count(0)}, ChatGPT: {labels.count(1)})")

    print(f"\nИтого: {len(all_texts)} текстов "
          f"(человек: {all_labels.count(0)}, "
          f"ChatGPT: {all_labels.count(1)})")
    return all_texts, all_labels
