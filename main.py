# Punkt wejścia programu — łączymy moduły w całość.

from pathlib import Path

from sklearn.dummy import DummyClassifier

from src.data_loader import load_dataset, split_dataset
from src.evaluation import evaluate
from src.experiment import run_experiment
from src.preprocessing import TextPreprocessor
from src.reporting import (
    save_class_distribution_plot,
    save_dataset_stats,
    save_preprocessing_examples,
    save_split_stats,
    save_vocabulary_size,
)

DATA_PATH = Path("data") / "SMSSpamCollection"
RESULTS_DIR = Path("results")
DATASET_DIR = RESULTS_DIR / "dataset"            # artefakty do rozdziału o zbiorze danych
CM_DIR = RESULTS_DIR / "confusion_matrices" / "default"   # macierze pomyłek: parametry domyślne


def main() -> None:
    # 1. Wczytanie danych
    df = load_dataset(DATA_PATH)

    # 2. Preprocessing: nowa kolumna 'clean' z oczyszczonym tekstem
    preprocessor = TextPreprocessor()                     # tworzymy obiekt raz
    df["clean"] = df["text"].apply(preprocessor.clean)    # clean() na każdym SMS-ie

    # 3. Artefakty do sprawozdania (zbiór i preprocessing)
    print(save_dataset_stats(df, DATASET_DIR))
    print(save_vocabulary_size(df, DATASET_DIR))
    print(save_preprocessing_examples(df, DATASET_DIR))
    save_class_distribution_plot(df, DATASET_DIR)
    print(f"\nZapisano pliki do: {DATASET_DIR}")

    # 4. Podział na zbiór uczący i testowy (stratyfikowany)
    train_df, test_df = split_dataset(df)
    print(save_split_stats(train_df, test_df, DATASET_DIR))

    # 5. Punkt odniesienia: model, który zawsze mówi "ham"
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train_df["clean"], train_df["y"])
    print("\nDummy:", evaluate(dummy, test_df["clean"], test_df["y"]))

    # 6. Wszystkie reprezentacje x wszystkie klasyfikatory (parametry domyślne, bez strojenia)
    results = run_experiment(train_df, test_df, CM_DIR)
    results.to_csv(RESULTS_DIR / "results_default.csv", index=False)
    print(results.sort_values("f1", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
