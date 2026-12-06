# Moduł uruchamiający eksperyment: każdy klasyfikator na każdej reprezentacji.
# Wynik: jedna tabela z metrykami + macierz pomyłek (PNG) dla każdego połączenia.

import time
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from src.classifiers import CLASSIFIERS
from src.evaluation import evaluate, save_confusion_matrix
from src.representations import REPRESENTATIONS


def build_pipeline(rep_name: str, clf_name: str) -> Pipeline:
    """Łączy wybraną reprezentację i klasyfikator w jeden Pipeline."""
    representation = REPRESENTATIONS[rep_name]
    classifier = CLASSIFIERS[clf_name](representation.dense)
    return Pipeline([
        ("vectorizer", representation.build()),  # tekst -> wektor
        ("classifier", classifier),              # wektor -> spam / ham
    ])


def run_experiment(
    train_df: pd.DataFrame, test_df: pd.DataFrame, cm_dir: Path
) -> pd.DataFrame:
    """Uczy i ocenia wszystkie połączenia reprezentacja x klasyfikator."""
    rows = []
    for rep_name in REPRESENTATIONS:          # pętla po reprezentacjach
        for clf_name in CLASSIFIERS:          # pętla po klasyfikatorach
            pipeline = build_pipeline(rep_name, clf_name)

            start = time.perf_counter()                       # start stopera
            pipeline.fit(train_df["clean"], train_df["y"])    # fit TYLKO na treningu
            fit_seconds = time.perf_counter() - start          # ile trwało uczenie

            metrics = evaluate(pipeline, test_df["clean"], test_df["y"])

            # Nazwa pliku bez znaków specjalnych, np. "tf-idf_logreg.png"
            file_name = f"{rep_name}_{clf_name}".lower().replace("-", "") + ".png"
            save_confusion_matrix(
                metrics["confusion_matrix"],
                title=f"{rep_name} + {clf_name}",
                path=cm_dir / file_name,
            )

            # Macierz pomyłek rozbijamy na 4 liczby, żeby zmieściła się w tabeli
            tn, fp, fn, tp = metrics["confusion_matrix"].ravel()
            rows.append({
                "representation": rep_name,
                "classifier": clf_name,
                "accuracy": round(metrics["accuracy"], 3),
                "precision": round(metrics["precision"], 3),
                "recall": round(metrics["recall"], 3),
                "f1": round(metrics["f1"], 3),
                "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                "fit_seconds": round(fit_seconds, 2),
            })
            print(f"{rep_name:8s} + {clf_name:13s} F1 = {metrics['f1']:.3f}")

    return pd.DataFrame(rows)
