import numpy as np
import os
import joblib
from tqdm import tqdm  # pip install tqdm  -- прогресс-бар
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from features import extract_features, load_gpt2
from dataset import load_hc3


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])


def train_on_hc3(model_path: str = "detector.pkl",
                 subset: str = "all",
                 test_size: float = 0.2,
                 cache_path: str = "features_cache.npz") -> tuple:

    # Загружаем кэш если есть
    if os.path.exists(cache_path):
        print(f"Найден кэш признаков: {cache_path}, загружаю...")
        data = np.load(cache_path)
        X, y = data["X"], data["y"]
        print(f"Загружено {len(X)} текстов из кэша.")
    else:
        texts, labels = load_hc3(subset=subset)
        gpt2_model, tokenizer = load_gpt2()
        print(f"Извлечение признаков из {len(texts)} текстов...")

        X = np.array([
            extract_features(t, gpt2_model, tokenizer)
            for t in tqdm(texts, desc="Признаки", unit="текст")
        ])
        y = np.array(labels)

        # Санитарная проверка
        X = np.nan_to_num(X, nan=0.0, posinf=10000.0, neginf=0.0)
        bad = np.sum(~np.isfinite(X))
        if bad > 0:
            print(f"⚠️  Исправлено {bad} некорректных значений в признаках")

        # Сохраняем кэш
        np.savez(cache_path, X=X, y=y)
        print(f"Кэш признаков сохранён: {cache_path}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, model_path)
    print(f"Модель сохранена: {model_path}")

    return pipeline, X_test, y_test

def predict(texts: list, model_path: str = "detector.pkl") -> np.ndarray:
    gpt2_model, tokenizer = load_gpt2()
    pipeline = joblib.load(model_path)
    X = np.array([extract_features(t, gpt2_model, tokenizer)
                  for t in texts])
    return pipeline.predict(X)


def predict_proba(texts: list,
                  model_path: str = "detector.pkl") -> np.ndarray:
    gpt2_model, tokenizer = load_gpt2()
    pipeline = joblib.load(model_path)
    X = np.array([extract_features(t, gpt2_model, tokenizer)
                  for t in texts])
    return pipeline.predict_proba(X)[:, 1]
