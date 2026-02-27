from classifier import train_on_hc3
from evaluate import evaluate
from features import extract_features, load_gpt2


def main():
    # Обучение на датасете HC3
    pipeline, X_test, y_test = train_on_hc3(
        model_path="detector.pkl",
        subset="all",
        test_size=0.2
    )

    # Оценка качества — F1-score основная метрика
    evaluate(X_test, y_test, pipeline)

    # Пример классификации новых текстов
    print("\n=== Пример классификации ===")
    gpt2_model, tokenizer = load_gpt2()
    examples = [
        "I think the best way to learn programming is just to practice every day.",
        "The optimal approach to learning programming involves consistent daily practice "
        "combined with systematic study of fundamental concepts and algorithms."
    ]
    for text in examples:
        features = extract_features(text, gpt2_model, tokenizer)
        pred = pipeline.predict([features])[0]
        label = "Синтетический" if pred == 1 else "Человеческий"
        print(f"  [{label}] {text[:60]}...")


if __name__ == "__main__":
    main()
