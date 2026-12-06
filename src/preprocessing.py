# Moduł odpowiedzialny za czyszczenie tekstu: lowercase, tokenizacja,
# usunięcie stopwords i lematyzacja.

import re  # wyrażenia regularne — do wycinania słów z tekstu

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Wzorzec tokenu: ciąg małych liter i/lub cyfr.
# Interpunkcja i emotki odpadają, cyfry zostają (ważne w spamie: numery, kwoty).
# re.compile — kompilujemy wzorzec raz, a nie przy każdym SMS-ie.
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class TextPreprocessor:
    """Czyści tekst: lowercase -> tokenizacja -> stopwords -> lematyzacja."""

    def __init__(self, language: str = "english") -> None:
        # Pobranie zasobów NLTK (tylko za pierwszym razem; quiet=True = bez komunikatów)
        nltk.download("stopwords", quiet=True)
        nltk.download("wordnet", quiet=True)

        # set zamiast listy: sprawdzenie "czy słowo jest w zbiorze" jest dużo szybsze
        self._stopwords = set(stopwords.words(language))
        self._lemmatizer = WordNetLemmatizer()
        # "_" na początku nazwy = pole wewnętrzne klasy, nie do używania z zewnątrz

    def tokenize(self, text: str) -> list[str]:
        """Zwraca listę oczyszczonych słów (format dla Word2Vec / Doc2Vec)."""
        lowered = text.lower()                    # 1. lowercase
        tokens = TOKEN_PATTERN.findall(lowered)   # 2. tokenizacja: wyciągnij wszystkie słowa
        return [
            self._lemmatizer.lemmatize(token)     # 4. lematyzacja: "prizes" -> "prize"
            for token in tokens
            if token not in self._stopwords       # 3. pomiń stopwords
        ]

    def clean(self, text: str) -> str:
        """Zwraca oczyszczony tekst ze spacjami (format dla BoW / TF-IDF)."""
        return " ".join(self.tokenize(text))      # sklej listę słów w jeden tekst