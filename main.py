from classifier import train_on_hc3
from evaluate import evaluate
from features import extract_features, load_gpt2


def main():
    # Обучение / загрузка из кэша
    pipeline, X_test, y_test = train_on_hc3(
        model_path="detector.pkl",
        subset="all",
        test_size=0.2
    )

    # Оценка качества
    evaluate(X_test, y_test, pipeline)

    # Загружаем GPT-2 один раз для интерактивного режима
    print("\nЗагрузка GPT-2 для классификации...")
    gpt2_model, tokenizer = load_gpt2()

    # Интерактивный режим
    print("\n=== Интерактивный детектор AI-текста ===")
    print("Введите текст для анализа. Для выхода нажмите Ctrl+C.\n")

    while True:
        try:
            text = input(">>> Введите текст: ").strip()

            if not text:
                print("  ⚠️  Пустой ввод, попробуйте снова.\n")
                continue

            features = extract_features(text, gpt2_model, tokenizer)
            pred = pipeline.predict([features])[0]
            proba = pipeline.predict_proba([features])[0]

            label = "🤖 Синтетический (AI)" if pred == 1 else "🧑 Человеческий"
            confidence = proba[pred] * 100

            print(f"\n  Результат:    {label}")
            print(f"  Уверенность:  {confidence:.1f}%")
            print(f"  (AI: {proba[1]*100:.1f}%  |  Человек: {proba[0]*100:.1f}%)\n")

        except KeyboardInterrupt:
            print("\n\nВыход. До свидания!")
            break


if __name__ == "__main__":
    main()
