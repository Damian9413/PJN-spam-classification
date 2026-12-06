# Osobny skrypt: z gotowego pliku results/results.csv tworzy zbiorcze tabele
# i rysunki do sprawozdania. Nie trzeba ponownie liczyć modeli (main.py).
#
# Uruchomienie:  python make_report.py

from pathlib import Path

import matplotlib
# Backend "Agg" tylko zapisuje wykresy do plików, bez okien. Domyślny na Windowsie
# TkAgg wywraca program ("main thread is not in main loop", Tcl_AsyncDelete), gdy
# joblib/Optuna liczą równolegle, a stare figury sprzątane są z innego wątku.
matplotlib.use("Agg")   # musi być PRZED importem pyplot (także w modułach src/)

import pandas as pd

from src.summary import (
    METHOD_ORDER,
    save_best_params,
    save_confusion_grid,
    save_f1_heatmap,
    save_results_table,
    save_tuning_comparison,
)

RESULTS_DIR = Path("results")
REPORT_DIR = RESULTS_DIR / "report"   # wszystko, co trafia do sprawozdania


def main() -> None:
    results = pd.read_csv(RESULTS_DIR / "results.csv")

    table = save_results_table(results, REPORT_DIR)
    print(table.to_string())

    comparison = save_tuning_comparison(results, REPORT_DIR)
    print("\nPorównanie metod strojenia:")
    print(comparison.to_string())

    save_best_params(results, REPORT_DIR)
    save_f1_heatmap(results, REPORT_DIR)
    for method in METHOD_ORDER:
        save_confusion_grid(results, method, REPORT_DIR)

    print(f"\nZapisano do: {REPORT_DIR}")


if __name__ == "__main__":
    main()