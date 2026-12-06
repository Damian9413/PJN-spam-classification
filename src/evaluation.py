# Moduł odpowiedzialny za ocenę modelu na zbiorze testowym
# i zapis macierzy pomyłek do PNG.

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate(model, X_test, y_test) -> dict:
    """Liczy metryki na zbiorze testowym. Model musi być już nauczony."""
    y_pred = model.predict(X_test)  # przewidywania modelu dla testu

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        # UWAGA: kolejność argumentów ma znaczenie — najpierw prawda, potem predykcja
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }


def save_confusion_matrix(cm, title: str, path: Path) -> None:
    """Zapisuje macierz pomyłek jako obrazek PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)  # utwórz folder, jeśli go nie ma

    display = ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"])
    display.plot(cmap="Blues", colorbar=False)   # niebieska skala, bez paska kolorów
    display.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()  # zamknij wykres, żeby nie zajmował pamięci
