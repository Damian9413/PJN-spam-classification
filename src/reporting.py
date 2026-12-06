# Moduł odpowiedzialny za zapisywanie artefaktów do sprawozdania
# (tabele CSV i wykresy PNG). Nie liczy modeli — tylko opisuje dane i wyniki.

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Czytelne nazwy klas do tabel i wykresów (w danych mamy 0/1)
CLASS_NAMES = {0: "ham", 1: "spam"}


def save_dataset_stats(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Zapisuje statystyki klas: liczebność, udział, średnie długości."""
    out_dir.mkdir(parents=True, exist_ok=True)  # utwórz folder, jeśli nie istnieje

    stats = (
        df.assign(  # dodaj tymczasowe kolumny pomocnicze (nie zmienia oryginalnego df)
            chars=df["text"].str.len(),                       # długość SMS-a w znakach
            words_before=df["text"].str.split().str.len(),    # liczba słów przed czyszczeniem
            words_after=df["clean"].str.split().str.len(),    # liczba słów po czyszczeniu
        )
        .groupby("y")  # policz osobno dla ham (0) i spam (1)
        .agg(          # dla każdej grupy: nazwa_wyniku=(kolumna, funkcja)
            count=("y", "size"),
            avg_chars=("chars", "mean"),
            avg_words_before=("words_before", "mean"),
            avg_words_after=("words_after", "mean"),
        )
    )
    stats["share"] = stats["count"] / stats["count"].sum()   # udział klasy w całym zbiorze
    stats = stats.rename(index=CLASS_NAMES).round(3)          # 0/1 -> ham/spam, 3 miejsca po przecinku

    stats.to_csv(out_dir / "dataset_stats.csv")
    return stats


def save_vocabulary_size(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Zapisuje rozmiar słownika (liczbę różnych słów) przed i po preprocessingu."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # set() zostawia tylko unikalne słowa; len() je liczy.
    # "Przed" liczymy po samym lower(), żeby nie zawyżać wyniku wielkością liter.
    vocab_before = len(set(" ".join(df["text"]).lower().split()))
    vocab_after = len(set(" ".join(df["clean"]).split()))

    vocab = pd.DataFrame(
        {"stage": ["before", "after"], "vocabulary_size": [vocab_before, vocab_after]}
    )
    vocab.to_csv(out_dir / "vocabulary_size.csv", index=False)  # index=False: bez kolumny 0,1,...
    return vocab


def save_preprocessing_examples(
    df: pd.DataFrame, out_dir: Path, per_class: int = 3
) -> pd.DataFrame:
    """Zapisuje losowe przykłady tekstu przed i po czyszczeniu — po kilka z każdej klasy."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # groupby + sample: po 'per_class' wiadomości z ham i ze spam.
    # random_state=42: za każdym razem te same przykłady (powtarzalność).
    examples = df.groupby("label").sample(n=per_class, random_state=42)[
        ["label", "text", "clean"]
    ]
    examples.to_csv(out_dir / "preprocessing_examples.csv", index=False)
    return examples


def save_class_distribution_plot(df: pd.DataFrame, out_dir: Path) -> None:
    """Zapisuje wykres słupkowy liczby wiadomości w każdej klasie."""
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = df["y"].map(CLASS_NAMES).value_counts()  # ham: 4827, spam: 747

    fig, ax = plt.subplots(figsize=(5, 4))  # fig = cały obrazek, ax = obszar wykresu
    ax.bar(counts.index, counts.values, color=["#4C72B0", "#C44E52"])

    # Podpisz każdy słupek jego wartością
    for label, value in zip(counts.index, counts.values):
        ax.text(label, value, str(value), ha="center", va="bottom")

    ax.set_title("Rozkład klas — SMS Spam Collection")
    ax.set_ylabel("Liczba wiadomości")
    fig.tight_layout()                                          # dopasuj marginesy
    fig.savefig(out_dir / "class_distribution.png", dpi=150)    # dpi=150: ostre w PDF
    plt.close(fig)  # zamknij wykres, żeby nie zajmował pamięci

    def save_split_stats(
            train_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: Path
    ) -> pd.DataFrame:
        """Zapisuje liczebność zbioru uczącego i testowego oraz udział spamu w każdym."""
        out_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        for name, part in [("train", train_df), ("test", test_df)]:
            rows.append({
                "split": name,
                "count": len(part),  # liczba wiadomości
                "spam": int(part["y"].sum()),  # suma jedynek = liczba spamu
                "spam_share": round(part["y"].mean(), 3),  # średnia z 0/1 = udział spamu
            })

        stats = pd.DataFrame(rows)  # lista słowników -> tabela (klucze = kolumny)
        stats.to_csv(out_dir / "split_stats.csv", index=False)
        return stats
def save_split_stats(
    train_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: Path
) -> pd.DataFrame:
    """Zapisuje liczebność zbioru uczącego i testowego oraz udział spamu w każdym."""
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, part in [("train", train_df), ("test", test_df)]:
        rows.append({
            "split": name,
            "count": len(part),                         # liczba wiadomości
            "spam": int(part["y"].sum()),               # suma jedynek = liczba spamu
            "spam_share": round(part["y"].mean(), 3),   # średnia z 0/1 = udział spamu
        })

    stats = pd.DataFrame(rows)  # lista słowników -> tabela (klucze = kolumny)
    stats.to_csv(out_dir / "split_stats.csv", index=False)
    return stats