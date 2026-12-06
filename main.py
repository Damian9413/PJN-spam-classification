from pathlib import Path

from src.data_loader import load_dataset  # nasza funkcja z pliku src/data_loader.py

# Ścieżka do zbioru; operator "/" na Path skleja ścieżki niezależnie od systemu.
DATA_PATH = Path("data") / "SMSSpamCollection"


def main() -> None:
    df = load_dataset(DATA_PATH)

    # Sprawdzenie zbioru: liczba wiadomości i rozkład klas
    print(f"Liczba wiadomości: {len(df)}")
    print(df["y"].value_counts())                         # liczebność: ile ham (0), ile spam (1)
    print(df["y"].value_counts(normalize=True).round(3))  # to samo jako proporcje


# Uruchom main() tylko wtedy, gdy odpalamy ten plik bezpośrednio
# (a nie gdy ktoś go importuje).
if __name__ == "__main__":
    main()