
from pathlib import Path

from src.data_loader import load_dataset
from src.preprocessing import TextPreprocessor
from src.reporting import (
    save_class_distribution_plot,
    save_dataset_stats,
    save_preprocessing_examples,
    save_vocabulary_size, save_split_stats,
)
from src.data_loader import load_dataset, split_dataset

DATA_PATH = Path("data") / "SMSSpamCollection"
RESULTS_DIR = Path("results")
DATASET_DIR = RESULTS_DIR / "dataset"   # artefakty do rozdziału 1 sprawozdania


def main() -> None:
    # 1. Wczytanie danych
    df = load_dataset(DATA_PATH)

    # 2. Preprocessing: nowa kolumna 'clean' z oczyszczonym tekstem
    preprocessor = TextPreprocessor()                     # tworzymy obiekt raz
    df["clean"] = df["text"].apply(preprocessor.clean)    # clean() na każdym SMS-ie

    # 3. Artefakty do sprawozdania (rozdział 1: zbiór i preprocessing)
    print(save_dataset_stats(df, DATASET_DIR))
    print(save_vocabulary_size(df, DATASET_DIR))
    print(save_preprocessing_examples(df, DATASET_DIR))
    save_class_distribution_plot(df, DATASET_DIR)
    print(f"\nZapisano pliki do: {DATASET_DIR}")

    # 4. Podział na zbiór uczący i testowy (stratyfikowany)
    train_df, test_df = split_dataset(df)
    print(save_split_stats(train_df, test_df, DATASET_DIR))


if __name__ == "__main__":
    main()