# Moduł z reprezentacjami tekstu (wektoryzatorami).
# Każda reprezentacja to funkcja zwracająca NOWY, nienauczony wektoryzator
# oraz informacja, czy daje wektory rzadkie, czy gęste.

from dataclasses import dataclass
from typing import Callable

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


@dataclass(frozen=True)
class Representation:
    """Opis reprezentacji: jak ją zbudować i czy daje wektory gęste."""
    build: Callable[[], object]   # funkcja bez argumentów, zwraca nowy wektoryzator
    dense: bool                   # False = rzadka (BoW, TF-IDF), True = gęsta (Word2Vec, Doc2Vec)


def build_bow() -> CountVectorizer:
    """Bag-of-Words: liczba wystąpień każdego słowa ze słownika."""
    # min_df=2: słowo musi wystąpić w min. 2 wiadomościach, żeby trafić do słownika
    return CountVectorizer(min_df=2)


def build_tfidf() -> TfidfVectorizer:
    """TF-IDF słowny: częstość słowa w SMS-ie ważona jego rzadkością w całym zbiorze."""
    # ngram_range=(1, 2): pojedyncze słowa i pary sąsiednich słów (np. "free entry")
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2)


# Rejestr reprezentacji — Word2Vec i Doc2Vec dopiszemy tutaj (z dense=True)
REPRESENTATIONS: dict[str, Representation] = {
    "BoW": Representation(build=build_bow, dense=False),
    "TF-IDF": Representation(build=build_tfidf, dense=False),
}
