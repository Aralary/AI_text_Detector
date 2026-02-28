import os
import numpy as np
import joblib
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from features import extract_features, load_gpt2
from dataset import load_english, load_coat


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced"
        ))
    ])


def train_on_hc3(model_path: str = "detector.pkl",
                 subset: str = "all",
                 test_size: float = 0.2,
                 cache_path: str = "features_cache.npz",
                 model_name: str = "gpt2") -> tuple:

    if os.path.exists(cache_path):
        print(f"Найден кэш признаков: {cache_path}, загружаю...")
        data = np.load(cache_path)
        X, y = data["X"], data["y"]
        print(f"Загружено {len(X)} текстов из кэша.")
    else:
        # Выбираем датасет по subset
        if subset == "ru":
            texts, labels = load_coat()
        else:
            texts, labels = load_english()

        gpt2_model, tokenizer = load_gpt2(model_name)
        print(f"Извлечение признаков из {len(texts)} текстов...")

        X = np.array([
            extract_features(t, gpt2_model, tokenizer)
            for t in tqdm(texts, desc="Признаки", unit="текст")
        ])
        y = np.array(labels)

        X = np.nan_to_num(X, nan=0.0, posinf=10000.0, neginf=0.0)
        bad = np.sum(~np.isfinite(X))
        if bad > 0:
            print(f"⚠️  Исправлено {bad} некорректных значений в признаках")

        np.savez(cache_path, X=X, y=y)
        print(f"Кэш признаков сохранён: {cache_path}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, model_path)
    print(f"Модель сохранена: {model_path}")

    return pipeline, X_test, y_test


def predict(texts: list,
            model_path: str = "detector.pkl",
            model_name: str = "gpt2") -> np.ndarray:
    gpt2_model, tokenizer = load_gpt2(model_name)
    pipeline = joblib.load(model_path)
    X = np.array([extract_features(t, gpt2_model, tokenizer) for t in texts])
    X = np.nan_to_num(X, nan=0.0, posinf=10000.0, neginf=0.0)
    return pipeline.predict(X)
