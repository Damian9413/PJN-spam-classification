
import csv
from pathlib import Path

import pandas as pd       # biblioteka do pracy z tabelami (DataFrame)

from sklearn.model_selection import train_test_split  # gotowa funkcja do podziału danych

# Mapowanie etykiet tekstowych na liczby — model potrzebuje 0/1, nie słów.
# Zgodnie z poleceniem: spam = 1, zwykła wiadomość (ham) = 0.
LABEL_MAP = {"ham": 0, "spam": 1}

# Parametry podziału — w jednym miejscu, żeby łatwo je było zmienić i opisać w sprawozdaniu
TEST_SIZE = 0.2       # 20% danych idzie do zbioru testowego
RANDOM_STATE = 35     # stałe ziarno losowania = powtarzalny podział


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

def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dzieli zbiór na uczący i testowy z zachowaniem proporcji klas."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["y"],            # te same proporcje spam/ham w obu częściach
        random_state=random_state,   # ten sam podział przy każdym uruchomieniu
    )
    # reset_index: numeruj wiersze od 0 w każdej części (bez "dziur" po losowaniu)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)