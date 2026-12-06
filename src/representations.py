# Moduł z reprezentacjami tekstu (wektoryzatorami).
# Każda reprezentacja to funkcja zwracająca NOWY obiekt wektoryzatora.
# Słownik nazwa -> funkcja pozwala w main.py przejść pętlą po wszystkich reprezentacjach.

from sklearn.feature_extraction.text import CountVectorizer


def build_bow() -> CountVectorizer:
    """Bag-of-Words: liczba wystąpień każdego słowa ze słownika."""
    # min_df=2: słowo musi wystąpić w min. 2 wiadomościach, żeby trafić do słownika
    return CountVectorizer(min_df=2)


# Rejestr reprezentacji — kolejne (TF-IDF, Word2Vec, Doc2Vec) dopiszemy tutaj
REPRESENTATIONS = {
    "BoW": build_bow,
}
