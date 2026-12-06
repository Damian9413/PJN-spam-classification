
import csv
from pathlib import Path

import pandas as pd       # biblioteka do pracy z tabelami (DataFrame)

# Mapowanie etykiet tekstowych na liczby — model potrzebuje 0/1, nie słów.
# Zgodnie z poleceniem: spam = 1, zwykła wiadomość (ham) = 0.
LABEL_MAP = {"ham": 0, "spam": 1}


def load_dataset(path: Path) -> pd.DataFrame:
    """Wczytuje SMS Spam Collection i dodaje liczbową etykietę y."""
    df = pd.read_csv(
        path,
        sep="\t",                    # kolumny oddziela tabulator, nie przecinek
        header=None,                 # plik nie ma nagłówka — pierwsza linia to już SMS
        names=["label", "text"],     # sami nadajemy nazwy kolumnom
        quoting=csv.QUOTE_NONE,      # cudzysłów to zwykły znak; inaczej pandas skleja kilka SMS-ów w jeden
        encoding="utf-8",            # kodowanie znaków — brak "krzaków"
    )
    # Nowa kolumna y: każda wartość z 'label' zamieniona wg słownika ("spam" -> 1, "ham" -> 0)
    df["y"] = df["label"].map(LABEL_MAP)
    return df