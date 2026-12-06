# Moduł uruchamiający eksperyment: każdy klasyfikator na każdej reprezentacji,
# dla wybranej metody strojenia ("default", "random", "grid" albo "optuna").
# Wynik: jedna tabela z metrykami + macierz pomyłek (PNG) dla każdego połączenia.

import time
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.classifiers import CLASSIFIERS
from src.evaluation import evaluate, save_confusion_matrix
from src.representations import REPRESENTATIONS
from src.tuning import build_search


def prepare_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Przygotowuje dane wejściowe dla każdej reprezentacji: (X_train, X_test).

    - rzadkie (BoW, TF-IDF): zostawiamy tekst; wektoryzator jest częścią Pipeline,
      więc strojenie może zmieniać jego parametry (min_df, ngram_range);
    - gęste (Word2Vec, Doc2Vec, GloVe): trening embeddingów jest drogi, więc (zgodnie z W6)
      liczymy wektory RAZ, przed strojeniem. Uczymy je tylko na zbiorze uczącym.
    """
    features = {}
    for rep_name, representation in REPRESENTATIONS.items():
        if not representation.dense:
            features[rep_name] = (train_df["clean"], test_df["clean"])
            continue   # przejdź do następnej reprezentacji

        start = time.perf_counter()
        vectorizer = representation.build()
        X_train = vectorizer.fit_transform(train_df["clean"])  # fit TYLKO na treningu
        X_test = vectorizer.transform(test_df["clean"])         # test: samo transform
        features[rep_name] = (X_train, X_test)
        print(f"{rep_name}: wektory {X_train.shape} policzone w "
              f"{time.perf_counter() - start:.1f} s")
        if hasattr(vectorizer, "coverage"):   # tylko gotowe embeddingi (GloVe)
            print(f"{rep_name}: pokrycie słownika (tokeny testu) = "
                  f"{vectorizer.coverage(test_df['clean']):.1%}")
    return features


def build_pipeline(rep_name: str, clf_name: str) -> Pipeline:
    """Łączy reprezentację i klasyfikator w jeden Pipeline."""
    representation = REPRESENTATIONS[rep_name]
    classifier = CLASSIFIERS[clf_name](representation.dense)

    if representation.dense:
        # Wektory są już policzone; skalujemy je (średnia 0, odchylenie 1),
        # bo SVM, LogReg i kNN są wrażliwe na skalę cech (W6, slajd o skalowaniu)
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ])
    return Pipeline([
        ("vectorizer", representation.build()),  # tekst -> wektor rzadki
        ("classifier", classifier),              # wektor -> spam / ham
    ])


def fit_model(method: str, rep_name: str, clf_name: str, X_train, y_train):
    """Uczy model wybraną metodą. Zwraca (nauczony model, info o strojeniu)."""
    pipeline = build_pipeline(rep_name, clf_name)

    if method == "default":
        pipeline.fit(X_train, y_train)            # parametry domyślne, bez strojenia
        return pipeline, {"cv_f1": None, "best_params": "", "n_candidates": 1}

    dense = REPRESENTATIONS[rep_name].dense
    search = build_search(method, pipeline, rep_name, clf_name, dense)
    search.fit(X_train, y_train)   # CV na treningu, potem refit najlepszego na CAŁYM treningu
    info = {
        "cv_f1": round(search.best_score_, 3),             # średnie F1 z 5 foldów dla zwycięzcy
        "best_params": str(search.best_params_),            # wybrane hiperparametry
        "n_candidates": len(search.cv_results_["params"]),  # ile zestawów sprawdzono
    }
    return search.best_estimator_, info                     # best_estimator_ = gotowy pipeline


def run_experiment(
    features: dict, y_train, y_test, method: str, cm_dir: Path
) -> pd.DataFrame:
    """Uczy i ocenia wszystkie połączenia reprezentacja x klasyfikator jedną metodą."""
    rows = []
    for rep_name, (X_train, X_test) in features.items():   # pętla po reprezentacjach
        for clf_name in CLASSIFIERS:                        # pętla po klasyfikatorach
            start = time.perf_counter()                     # start stopera
            model, info = fit_model(method, rep_name, clf_name, X_train, y_train)
            fit_seconds = time.perf_counter() - start       # czas uczenia + strojenia

            # Test oglądamy raz: dopiero tutaj, na już wybranym modelu
            metrics = evaluate(model, X_test, y_test)

            # Nazwa pliku bez znaków specjalnych, np. "tfidf_logreg.png"
            file_name = f"{rep_name}_{clf_name}".lower().replace("-", "") + ".png"
            save_confusion_matrix(
                metrics["confusion_matrix"],
                title=f"{rep_name} + {clf_name} ({method})",
                path=cm_dir / method / file_name,
            )

            # Macierz pomyłek rozbijamy na 4 liczby, żeby zmieściła się w tabeli
            tn, fp, fn, tp = metrics["confusion_matrix"].ravel()
            rows.append({
                "tuning": method,
                "representation": rep_name,
                "classifier": clf_name,
                "accuracy": round(metrics["accuracy"], 3),
                "precision": round(metrics["precision"], 3),
                "recall": round(metrics["recall"], 3),
                "f1": round(metrics["f1"], 3),
                "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                **info,                                   # cv_f1, best_params, n_candidates
                "fit_seconds": round(fit_seconds, 2),
            })
            print(f"[{method:7s}] {rep_name:11s} + {clf_name:13s} "
                  f"F1 = {metrics['f1']:.3f}  ({fit_seconds:.1f} s)")

    return pd.DataFrame(rows)