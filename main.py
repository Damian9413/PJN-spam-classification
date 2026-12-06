from pathlib import Path

from src.data_loader import load_dataset
from src.preprocessing import TextPreprocessor

DATA_PATH = Path("data") / "SMSSpamCollection"


def main() -> None:
    df = load_dataset(DATA_PATH)

    # Sprawdzenie zbioru: liczba wiadomości i rozkład klas
    print(f"Liczba wiadomości: {len(df)}")
    print(df["y"].value_counts())
    print(df["y"].value_counts(normalize=True).round(3))

    # Preprocessing: nowa kolumna 'clean' z oczyszczonym tekstem
    preprocessor = TextPreprocessor()                 # tworzymy obiekt raz
    df["clean"] = df["text"].apply(preprocessor.clean)  # .apply = wywołaj clean() na każdym SMS-ie

    # Podgląd: jak tekst wygląda przed i po czyszczeniu (3 przykłady)
    for original, cleaned in zip(df["text"].head(3), df["clean"].head(3)):
        print(f"\nPRZED: {original}\nPO:    {cleaned}")


if __name__ == "__main__":
    main()