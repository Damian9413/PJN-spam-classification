# Moduł tworzący ZBIORCZE artefakty do sprawozdania z pliku results/results.csv:
#   - tabela wyników: reprezentacja x klasyfikator x metoda strojenia (accuracy, F1),
#   - tabela wybranych hiperparametrów,
#   - porównanie metod strojenia (średnie F1, czas, liczba sprawdzonych zestawów),
#   - mapa cieplna F1 (jeden rysunek, cztery panele: default / random / grid / optuna),
#   - siatka 6 x 7 macierzy pomyłek dla każdej metody strojenia.
# Nie uczy żadnych modeli — tylko czyta gotowe wyniki.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.classifiers import CLASSIFIERS
from src.representations import REPRESENTATIONS

# Kolejność wierszy i kolumn taka jak w rejestrach (a nie alfabetyczna)
REP_ORDER = list(REPRESENTATIONS)          # ["BoW", "TF-IDF", "TF-IDF-char", ...]
CLF_ORDER = list(CLASSIFIERS)              # ["NaiveBayes", "LogReg", ...]
METHOD_ORDER = ["default", "random", "grid", "optuna"]
METHOD_LABELS = {
    "default": "domyślne",
    "random": "random search",
    "grid": "grid search",
    "optuna": "Optuna",
}


def save_results_table(results: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Tabela do sprawozdania: wiersz = reprezentacja + klasyfikator,
    kolumny = accuracy i F1 dla każdej metody strojenia."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # pivot: z "długiej" tabeli (168 wierszy) robimy "szeroką" (42 wiersze)
    table = results.pivot_table(
        index=["representation", "classifier"],
        columns="tuning",
        values=["accuracy", "f1"],
    )
    # Kolumny dostają nazwy typu "random_f1" zamiast dwupoziomowych nagłówków
    table.columns = [f"{method}_{metric}" for metric, method in table.columns]
    ordered_columns = [f"{m}_{metric}" for m in METHOD_ORDER for metric in ("accuracy", "f1")]
    table = table[ordered_columns]

    # Sortowanie wierszy w kolejności z rejestrów
    table = table.reindex(
        pd.MultiIndex.from_product([REP_ORDER, CLF_ORDER], names=table.index.names)
    ).round(3)

    table.to_csv(out_dir / "results_table.csv")
    return table


def save_best_params(results: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Tabela hiperparametrów wybranych przez random search, grid search i Optunę."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned = results[results["tuning"] != "default"]
    params = tuned[["tuning", "representation", "classifier", "cv_f1", "f1", "best_params"]]
    params.to_csv(out_dir / "best_params.csv", index=False)
    return params


def save_tuning_comparison(results: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Porównanie metod strojenia: średnie F1 (CV i test), łączny czas, liczba zestawów."""
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison = results.groupby("tuning").agg(
        mean_test_f1=("f1", "mean"),
        median_test_f1=("f1", "median"),
        max_test_f1=("f1", "max"),
        mean_cv_f1=("cv_f1", "mean"),            # dla "default" brak CV -> NaN
        total_seconds=("fit_seconds", "sum"),
        candidates_per_pair=("n_candidates", "mean"),
    ).reindex(METHOD_ORDER).round(3)

    # Ile razy dana metoda dała najlepsze F1 na teście dla pary (remisy liczą się każdej)
    wide = results.pivot_table(index=["representation", "classifier"],
                               columns="tuning", values="f1")
    best = wide.eq(wide.max(axis=1), axis=0).sum()
    comparison["wins"] = best.reindex(METHOD_ORDER)

    comparison.to_csv(out_dir / "tuning_comparison.csv")

    # Średnie F1 na reprezentację dla każdej metody (tabela do sprawozdania)
    per_rep = results.pivot_table(index="representation", columns="tuning", values="f1")
    per_rep = per_rep.reindex(index=REP_ORDER, columns=METHOD_ORDER).round(3)
    per_rep.to_csv(out_dir / "mean_f1_per_representation.csv")

    per_clf = results.pivot_table(index="classifier", columns="tuning", values="f1")
    per_clf = per_clf.reindex(index=CLF_ORDER, columns=METHOD_ORDER).round(3)
    per_clf.to_csv(out_dir / "mean_f1_per_classifier.csv")
    return comparison


def save_f1_heatmap(results: pd.DataFrame, out_dir: Path) -> None:
    """Mapa cieplna F1 (reprezentacja x klasyfikator), osobny panel na metodę strojenia."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Siatka 2 x 2 paneli (4 metody). Skala wspólna 0.70-0.96: różnice w czołówce
    # są małe, więc szeroka skala zlewałaby je w jeden kolor. Wartości poniżej 0.70
    # (kNN z parametrami domyślnymi) dostają najjaśniejszy kolor, liczba w komórce zostaje.
    vmin, vmax = 0.70, 0.96
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    for ax, method in zip(axes.flat, METHOD_ORDER):
        part = results[results["tuning"] == method]
        grid = part.pivot(index="representation", columns="classifier", values="f1")
        grid = grid.reindex(index=REP_ORDER, columns=CLF_ORDER)

        # vmin/vmax wspólne dla wszystkich paneli, żeby kolory dało się porównać
        image = ax.imshow(grid.values, cmap="Blues", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(CLF_ORDER)), CLF_ORDER, rotation=30, ha="right")
        ax.set_yticks(range(len(REP_ORDER)), REP_ORDER)
        ax.set_title(f"F1 — {METHOD_LABELS[method]}")

        # Wpisz wartość F1 w każdą komórkę
        for i in range(len(REP_ORDER)):
            for j in range(len(CLF_ORDER)):
                value = grid.values[i, j]
                color = "white" if value > 0.91 else "black"   # czytelność na ciemnym tle
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color=color, fontsize=9)

    fig.subplots_adjust(hspace=0.35)   # odstęp, żeby podpisy osi nie nachodziły na tytuły
    fig.colorbar(image, ax=axes, shrink=0.6, label="F1 (spam)")
    fig.savefig(out_dir / "f1_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_grid(results: pd.DataFrame, method: str, out_dir: Path) -> None:
    """Jeden rysunek z 42 macierzami pomyłek (6 reprezentacji x 7 klasyfikatorów)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    part = results[results["tuning"] == method].set_index(["representation", "classifier"])

    fig, axes = plt.subplots(
        len(REP_ORDER), len(CLF_ORDER), figsize=(3 * len(CLF_ORDER), 3 * len(REP_ORDER))
    )
    for i, rep_name in enumerate(REP_ORDER):          # enumerate: (numer, wartość)
        for j, clf_name in enumerate(CLF_ORDER):
            row = part.loc[(rep_name, clf_name)]
            # Odtwarzamy macierz 2x2 z czterech liczb zapisanych w tabeli
            cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])

            ax = axes[i, j]
            ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(
                ax=ax, cmap="Blues", colorbar=False
            )
            ax.set_title(f"{rep_name} + {clf_name}\nF1 = {row['f1']:.3f}", fontsize=9)
            ax.set_xlabel("")   # bez powtarzania podpisów osi w każdej z 42 komórek
            ax.set_ylabel("")

    fig.supxlabel("Przewidziana klasa")
    fig.supylabel("Prawdziwa klasa")
    fig.suptitle(f"Macierze pomyłek — {METHOD_LABELS[method]}", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / f"confusion_grid_{method}.png", dpi=150)
    plt.close(fig)