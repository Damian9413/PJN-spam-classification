# Punkt wejścia programu — łączymy moduły w całość.

from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset, split_dataset
from src.evaluation import evaluate, save_confusion_matrix
from src.preprocessing import TextPreprocessor
from src.reporting import (
    save_class_distribution_plot,
    save_dataset_stats,
    save_preprocessing_examples,
    save_split_stats,
    save_vocabulary_size,
)
from src.representations import build_bow

DATA_PATH = Path("data") / "SMSSpamCollection"
RESULTS_DIR = Path("results")
DATASET_DIR = RESULTS_DIR / "dataset"            # artefakty do rozdziału o zbiorze danych
CM_DIR = RESULTS_DIR / "confusion_matrices"      # macierze pomyłek (PNG) do archiwum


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

    # 6. Pierwszy prawdziwy model: Bag-of-Words + Naive Bayes w jednym Pipeline
    pipeline = Pipeline([
        ("vectorizer", build_bow()),       # krok 1: tekst -> wektor liczb
        ("classifier", MultinomialNB()),   # krok 2: wektor -> spam / ham
    ])
    pipeline.fit(train_df["clean"], train_df["y"])  # fit TYLKO na treningu

    metrics = evaluate(pipeline, test_df["clean"], test_df["y"])
    print("\nBoW + MultinomialNB:", metrics)

    save_confusion_matrix(
        metrics["confusion_matrix"],
        title="BoW + MultinomialNB",
        path=CM_DIR / "bow_multinomialnb.png",
    )


if __name__ == "__main__":
    main()
