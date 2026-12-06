# Moduł z gęstymi reprezentacjami tekstu: Word2Vec (średnia) i Doc2Vec.
# Obie klasy mają interfejs scikit-learn (fit / transform), więc zachowują się
# dokładnie tak jak CountVectorizer czy TfidfVectorizer.
#
# Wejście: oczyszczony tekst (kolumna 'clean'), np. "free entry win cash".
# Wyjście: macierz numpy o wymiarach (liczba SMS-ów) x (vector_size).

import numpy as np
from gensim.models import Word2Vec
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.base import BaseEstimator, TransformerMixin


def _tokenize(texts) -> list[list[str]]:
    """Tekst po preprocessingu ma słowa oddzielone spacjami -> lista list słów."""
    return [text.split() for text in texts]


class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    """Word2Vec + średnia: wektor SMS-a = średnia wektorów jego słów."""

    # BaseEstimator wymaga, żeby __init__ tylko zapisywał parametry pod tymi samymi nazwami
    def __init__(self, vector_size=100, window=5, min_count=2, sg=1, epochs=20, seed=42):
        self.vector_size = vector_size   # długość wektora słowa (i całego SMS-a)
        self.window = window             # ile słów w lewo i w prawo to "kontekst"
        self.min_count = min_count       # pomiń słowa występujące rzadziej niż min_count razy
        self.sg = sg                     # 1 = skip-gram (lepszy przy małych danych), 0 = CBOW
        self.epochs = epochs             # ile razy model przechodzi przez cały zbiór
        self.seed = seed                 # ziarno losowania = powtarzalność

    def fit(self, X, y=None):
        """Uczy wektory słów na tekstach treningowych (etykiety y nie są używane)."""
        self.model_ = Word2Vec(
            sentences=_tokenize(X),
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            epochs=self.epochs,
            seed=self.seed,
            workers=1,   # 1 wątek: wolniej, ale wynik jest powtarzalny
        )
        return self      # konwencja sklearn: fit zwraca sam obiekt

    def transform(self, X) -> np.ndarray:
        """Zamienia każdy SMS na średnią wektorów jego słów."""
        return np.vstack([self._average(tokens) for tokens in _tokenize(X)])
        # np.vstack: skleja listę wektorów w jedną macierz (wiersz = SMS)

    def _average(self, tokens: list[str]) -> np.ndarray:
        """Średnia wektorów słów znanych modelowi; wektor zer, gdy nie zna żadnego."""
        known = [token for token in tokens if token in self.model_.wv]
        if not known:
            return np.zeros(self.vector_size)
        return self.model_.wv[known].mean(axis=0)   # axis=0: średnia po słowach


class Doc2VecVectorizer(BaseEstimator, TransformerMixin):
    """Doc2Vec: model uczy się wektora od razu dla całego dokumentu."""

    def __init__(self, vector_size=100, min_count=2, epochs=40, dm=0, seed=42):
        self.vector_size = vector_size
        self.min_count = min_count
        self.epochs = epochs
        self.dm = dm        # 0 = PV-DBOW (wariant z W6 dla SMS-ów), 1 = PV-DM
        self.seed = seed

    def fit(self, X, y=None):
        """Uczy model Doc2Vec na tekstach treningowych."""
        # TaggedDocument: lista słów + "etykieta" dokumentu (tu: jego numer)
        tagged = [
            TaggedDocument(words=tokens, tags=[i])
            for i, tokens in enumerate(_tokenize(X))
        ]
        self.model_ = Doc2Vec(
            tagged,
            vector_size=self.vector_size,
            min_count=self.min_count,
            epochs=self.epochs,
            dm=self.dm,
            seed=self.seed,
            workers=1,
        )
        return self

    def transform(self, X) -> np.ndarray:
        """Wektor każdego SMS-a liczony przez infer_vector.

        Pułapka nr 2 z W6: wektory TRENINGOWE też liczymy przez infer_vector,
        a nie bierzemy z model_.dv. Wtedy trening i test są w tej samej przestrzeni.
        """
        return np.vstack([self.model_.infer_vector(tokens) for tokens in _tokenize(X)])
