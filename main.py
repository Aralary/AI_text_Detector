import argparse
from classifier import train_on_hc3
from evaluate import evaluate
from features import extract_features, load_gpt2


def parse_args():
    parser = argparse.ArgumentParser(description="AI Text Detector")
    parser.add_argument(
        "--lang",
        choices=["en", "ru"],
        default="en",
        help="Язык текстов: 'en' (HC3, GPT-2) или 'ru' (CoAT, ruGPT-3)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.lang == "ru":
        model_name = "sberbank-ai/rugpt3medium_based_on_gpt2"
        model_path = "detector_ru.pkl"
        cache_path = "features_cache_ru.npz"
        subset = "ru"
    else:
        model_name = "gpt2"
        model_path = "detector_en.pkl"
        cache_path = "features_cache_en.npz"
        subset = "all"

    print(f"\n🌐 Язык: {'Русский (CoAT + ruGPT-3)' if args.lang == 'ru' else 'Английский (HC3 + GPT-2)'}")

    pipeline, X_test, y_test = train_on_hc3(
        model_path=model_path,
        cache_path=cache_path,
        subset=subset,
        model_name=model_name,
    )

    evaluate(X_test, y_test, pipeline)

    # Загружаем GPT-2 / ruGPT-3 один раз для интерактивного режима
    print("\nЗагрузка языковой модели для классификации...")
    gpt2_model, tokenizer = load_gpt2(model_name)

    print("\n=== Интерактивный детектор AI-текста ===")
    print("Введите текст для анализа. Для выхода нажмите Ctrl+C.\n")

    while True:
        try:
            text = input(">>> Введите текст: ").strip()

            if not text:
                print("  ⚠️  Пустой ввод, попробуйте снова.\n")
                continue

            word_count = len(text.split())
            if word_count < 50:
                print(f"  ⚠️  Текст короткий ({word_count} слов) — точность может быть снижена.")
            elif word_count > 400:
                print(f"  ℹ️  Текст длинный ({word_count} слов) — модель анализирует первые ~400 слов.")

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
