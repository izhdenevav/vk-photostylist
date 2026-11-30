from vk_photostylist.infer import OpenRouterClassifier


def main() -> None:
    classifier = OpenRouterClassifier()

    print("VK PhotoStylist LLM classifier")
    print("Введите запрос пользователя.")
    print("Для выхода: exit")
    print()

    while True:
        user_text = input("Запрос: ").strip()

        if user_text.lower() in {
            "exit",
            "quit",
            "q",
        }:
            break

        if not user_text:
            continue

        try:
            result = classifier.classify_detailed(
                user_text
            )

            print()
            print(f"Style:      {result.style.value}")
            print(f"Raw output: {result.raw_output}")
            print(f"Valid JSON: {result.valid_json}")
            print(f"Attempts:   {result.attempts}")
            print()

        except Exception as error:
            print()
            print(
                f"Ошибка при обращении к OpenRouter: "
                f"{error}"
            )
            print()


if __name__ == "__main__":
    main()