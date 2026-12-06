# Punkt wejścia programu — łączymy moduły w całość.

from pathlib import Path

import matplotlib
# Backend "Agg" tylko zapisuje wykresy do plików, bez okien. Domyślny na Windowsie
# TkAgg wywraca program ("main thread is not in main loop", Tcl_AsyncDelete), gdy
# joblib/Optuna liczą równolegle, a stare figury sprzątane są z innego wątku.
matplotlib.use("Agg")   # musi być PRZED importem pyplot (także w modułach src/)

import pandas as pd

from sklearn.dummy import DummyClassifier

from src.data_loader import load_dataset, split_dataset
from src.evaluation import evaluate
from src.experiment import prepare_features, run_experiment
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
CM_DIR = RESULTS_DIR / "confusion_matrices"     # macierze pomyłek: podfolder na każdą metodę
# domyślne parametry, random search, grid search, Optuna (TPE)
TUNING_METHODS = ["default", "random", "grid", "optuna"]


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

    # 6. Wektory dla każdej reprezentacji (gęste liczymy raz, przed strojeniem)
    features = prepare_features(train_df, test_df)

    # 7. Wszystkie reprezentacje x wszystkie klasyfikatory x każda metoda strojenia
    all_results = []
    for method in TUNING_METHODS:
        all_results.append(
            run_experiment(features, train_df["y"], test_df["y"], method, CM_DIR)
        )

    results = pd.concat(all_results, ignore_index=True)   # sklej tabele w jedną
    results.to_csv(RESULTS_DIR / "results.csv", index=False)

    # Podgląd: kolumny bez długich best_params, posortowane od najlepszego F1
    preview = results.drop(columns=["best_params"]).sort_values("f1", ascending=False)
    print(preview.to_string(index=False))


if __name__ == "__main__":
    main()