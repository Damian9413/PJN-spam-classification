# Moduł z reprezentacjami tekstu (wektoryzatorami).
# Każda reprezentacja to funkcja zwracająca NOWY, nienauczony wektoryzator
# oraz informacja, czy daje wektory rzadkie, czy gęste.

from dataclasses import dataclass
from typing import Callable

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.embeddings import Doc2VecVectorizer, PretrainedMeanVectorizer, Word2VecVectorizer


@dataclass(frozen=True)
class Representation:
    """Opis reprezentacji: jak ją zbudować i czy daje wektory gęste."""
    build: Callable[[], object]   # funkcja bez argumentów, zwraca nowy wektoryzator
    dense: bool                   # False = rzadka (BoW, TF-IDF, TF-IDF znakowy), True = gęsta (Word2Vec, Doc2Vec, GloVe)


def build_bow() -> CountVectorizer:
    """Bag-of-Words: liczba wystąpień każdego słowa ze słownika."""
    # min_df=2: słowo musi wystąpić w min. 2 wiadomościach, żeby trafić do słownika
    return CountVectorizer(min_df=2)


def build_tfidf() -> TfidfVectorizer:
    """TF-IDF słowny: częstość słowa w SMS-ie ważona jego rzadkością w całym zbiorze."""
    # ngram_range=(1, 2): pojedyncze słowa i pary sąsiednich słów (np. "free entry")
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2)


def build_tfidf_char() -> TfidfVectorizer:
    """TF-IDF znakowy: zamiast słów liczymy n-gramy znaków (3-5 znaków).

    analyzer="char_wb": n-gramy tworzymy tylko wewnątrz słów (z dopisaną spacją
    na brzegach), więc np. "free" daje " fr", "fre", "ree", "ee ", " fre", ...
    Dzięki temu literówki i odmiany ("winner", "winning", "win") mają wspólne cechy.
    """
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)


def build_word2vec() -> Word2VecVectorizer:
    """Word2Vec (skip-gram, 100 wymiarów) + średnia wektorów słów."""
    return Word2VecVectorizer(vector_size=100, window=5, min_count=2, sg=1, epochs=20)


def build_doc2vec() -> Doc2VecVectorizer:
    """Doc2Vec PV-DBOW (dm=0), 100 wymiarów."""
    return Doc2VecVectorizer(vector_size=100, min_count=2, epochs=40, dm=0)


def build_glove() -> PretrainedMeanVectorizer:
    """Gotowe wektory GloVe (100 wymiarów) + średnia wektorów słów."""
    return PretrainedMeanVectorizer(model_name="glove-wiki-gigaword-100")


# Rejestr reprezentacji (poziom 5.0: 6 reprezentacji, w tym co najmniej jedna gotowa)
REPRESENTATIONS: dict[str, Representation] = {
    "BoW": Representation(build=build_bow, dense=False),
    "TF-IDF": Representation(build=build_tfidf, dense=False),
    "TF-IDF-char": Representation(build=build_tfidf_char, dense=False),
    "Word2Vec": Representation(build=build_word2vec, dense=True),
    "Doc2Vec": Representation(build=build_doc2vec, dense=True),
    "GloVe": Representation(build=build_glove, dense=True),
}