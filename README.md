# PJN — Laboratorium 4: wektoryzacja tekstu i klasyfikacja spamu

**Autorzy:** Damian Skiba, Bartłomiej Żądło
**Zadanie:** A — detekcja spamu (SMS Spam Collection)
**Poziom:** 5.0

Porównujemy 6 reprezentacji tekstu i 7 klasyfikatorów. Każdy klasyfikator uruchamiamy
na każdej reprezentacji w czterech wariantach: z parametrami domyślnymi, z random search,
z grid search i z Optuną. Daje to 6 × 7 × 4 = 168 modeli.

| Grupa  | Reprezentacja        | Parametry                                                       |
|--------|----------------------|-----------------------------------------------------------------|
| rzadka | Bag-of-Words         | `CountVectorizer(min_df=2)`                                     |
| rzadka | TF-IDF słowny        | `TfidfVectorizer(ngram_range=(1, 2), min_df=2)`                 |
| rzadka | TF-IDF znakowy       | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` |
| gęsta  | Word2Vec + średnia   | skip-gram, 100 wymiarów, okno 5, `min_count=2`, 20 epok         |
| gęsta  | Doc2Vec              | PV-DBOW (`dm=0`), 100 wymiarów, `min_count=2`, 40 epok          |
| gotowa | GloVe + średnia      | `glove-wiki-gigaword-100` (gensim-data)                         |

**Klasyfikatory:** Naive Bayes (MultinomialNB dla reprezentacji rzadkich, GaussianNB dla
gęstych), LogisticRegression, LinearSVC, SVC (jądro RBF), RandomForest, kNN, ExtraTrees.

**Strojenie:** 5-krotna stratyfikowana walidacja krzyżowa na zbiorze uczącym, kryterium F1 (spam):
- grid search: każda kombinacja z małej siatki,
- random search: 20 losowych zestawów z szerokich zakresów,
- Optuna: 30 prób, sampler TPE, te same zakresy co random search.

## Uruchomienie

1. Python 3.11+ i biblioteki:
   ```
   pip install -r requirements.txt
   ```
2. Zbiór danych (nie jest dołączony): pobierz SMS Spam Collection z
   https://archive.ics.uci.edu/dataset/228 i zapisz plik `SMSSpamCollection` jako
   `data/SMSSpamCollection`.
3. Eksperyment, czyli wszystkie modele, metryki i macierze pomyłek (trwa ok. 40–60 min,
   najdłużej SVC RBF na TF-IDF znakowym):
   ```
   python main.py
   ```
   Przy pierwszym uruchomieniu NLTK pobierze stopwords i WordNet, a gensim pobierze GloVe
   (ok. 128 MB, do `~/gensim-data`).
4. Tabele i rysunki zbiorcze do sprawozdania (z gotowego `results/results.csv`, bez ponownego uczenia):
   ```
   python make_report.py
   ```

Na Windowsie, jeśli `python` nie działa, użyj `py main.py`.

## Struktura

```
main.py                 punkt wejścia: dane -> preprocessing -> podział -> eksperyment
make_report.py          zbiorcze tabele i rysunki z results/results.csv
src/data_loader.py      wczytanie zbioru, podział 80/20 (stratyfikowany, random_state=35)
src/preprocessing.py    lowercase, tokenizacja, stopwords (NLTK), lematyzacja (WordNet)
src/representations.py  rejestr 6 reprezentacji
src/embeddings.py       Word2Vec, Doc2Vec, GloVe jako transformery sklearn
src/classifiers.py      rejestr 7 klasyfikatorów
src/tuning.py           grid search, random search, Optuna
src/experiment.py       pętla reprezentacja x klasyfikator x metoda strojenia
src/evaluation.py       metryki i macierze pomyłek
src/reporting.py        statystyki zbioru (rozdział o danych)
src/summary.py          tabele zbiorcze, mapa cieplna F1, siatki macierzy pomyłek
```

## Wyniki

- `results/results.csv`: wszystkie 168 modeli (accuracy, precision, recall, F1, TN/FP/FN/TP,
  wybrane hiperparametry, F1 z CV, czas)
- `results/report/results_table.csv`: tabela reprezentacja × klasyfikator × metoda (accuracy, F1)
- `results/report/tuning_comparison.csv`: porównanie metod strojenia
- `results/report/f1_heatmap.png`: mapa cieplna F1 dla 4 metod
- `results/report/confusion_grid_<metoda>.png`: 42 macierze pomyłek na jednym rysunku
- `results/confusion_matrices/<metoda>/*.png`: pojedyncze macierze pomyłek (PNG)

### F1-score (spam) na zbiorze testowym

Pełna tabela z accuracy: `results/report/results_table.csv`.

| Reprezentacja | Klasyfikator | domyślne | random | grid | Optuna |
|---|---|---|---|---|---|
| BoW | NaiveBayes | 0.925 | 0.932 | 0.941 | 0.941 |
| BoW | LogReg | 0.937 | 0.929 | 0.929 | 0.940 |
| BoW | LinearSVC | 0.940 | 0.936 | 0.936 | 0.936 |
| BoW | SVC_RBF | 0.928 | 0.924 | 0.924 | 0.928 |
| BoW | RandomForest | 0.917 | 0.916 | 0.924 | 0.920 |
| BoW | kNN | 0.525 | 0.890 | 0.897 | 0.910 |
| BoW | ExtraTrees | 0.892 | 0.915 | 0.916 | 0.922 |
| TF-IDF | NaiveBayes | 0.875 | 0.931 | 0.931 | 0.933 |
| TF-IDF | LogReg | 0.898 | 0.928 | 0.928 | 0.934 |
| TF-IDF | LinearSVC | 0.934 | 0.944 | 0.927 | 0.927 |
| TF-IDF | SVC_RBF | 0.929 | 0.937 | 0.929 | 0.929 |
| TF-IDF | RandomForest | 0.928 | 0.940 | 0.936 | 0.936 |
| TF-IDF | kNN | 0.415 | 0.903 | 0.869 | 0.895 |
| TF-IDF | ExtraTrees | 0.908 | 0.910 | 0.912 | 0.926 |
| TF-IDF-char | NaiveBayes | 0.886 | 0.936 | 0.932 | 0.932 |
| TF-IDF-char | LogReg | 0.915 | 0.959 | 0.951 | **0.962** |
| TF-IDF-char | LinearSVC | 0.951 | **0.954** | **0.954** | **0.954** |
| TF-IDF-char | SVC_RBF | 0.936 | 0.951 | 0.947 | **0.954** |
| TF-IDF-char | RandomForest | 0.947 | 0.955 | 0.947 | **0.958** |
| TF-IDF-char | kNN | 0.472 | 0.906 | 0.897 | 0.908 |
| TF-IDF-char | ExtraTrees | 0.932 | **0.954** | 0.936 | 0.947 |
| Word2Vec | NaiveBayes | 0.850 | 0.850 | 0.850 | 0.850 |
| Word2Vec | LogReg | 0.873 | 0.875 | 0.873 | 0.875 |
| Word2Vec | LinearSVC | 0.875 | 0.873 | 0.876 | 0.879 |
| Word2Vec | SVC_RBF | 0.925 | 0.940 | 0.940 | 0.944 |
| Word2Vec | RandomForest | 0.934 | 0.922 | 0.934 | 0.915 |
| Word2Vec | kNN | 0.927 | 0.927 | 0.927 | 0.920 |
| Word2Vec | ExtraTrees | 0.937 | 0.938 | 0.937 | 0.938 |
| Doc2Vec | NaiveBayes | 0.785 | 0.790 | 0.785 | 0.790 |
| Doc2Vec | LogReg | 0.889 | 0.885 | 0.888 | 0.885 |
| Doc2Vec | LinearSVC | 0.879 | 0.879 | 0.879 | 0.879 |
| Doc2Vec | SVC_RBF | 0.931 | 0.931 | 0.931 | 0.941 |
| Doc2Vec | RandomForest | 0.919 | 0.919 | 0.923 | 0.919 |
| Doc2Vec | kNN | 0.886 | 0.917 | 0.916 | 0.917 |
| Doc2Vec | ExtraTrees | 0.924 | 0.919 | 0.924 | 0.919 |
| GloVe | NaiveBayes | 0.703 | 0.701 | 0.701 | 0.701 |
| GloVe | LogReg | 0.756 | 0.746 | 0.744 | 0.746 |
| GloVe | LinearSVC | 0.750 | 0.750 | 0.750 | 0.750 |
| GloVe | SVC_RBF | 0.925 | 0.937 | 0.940 | 0.925 |
| GloVe | RandomForest | 0.871 | 0.874 | 0.875 | 0.878 |
| GloVe | kNN | 0.834 | 0.888 | 0.888 | 0.895 |
| GloVe | ExtraTrees | 0.849 | 0.889 | 0.836 | 0.889 |

Pogrubione: F1 ≥ 0,95.

### Porównanie metod strojenia

| Metoda | średnie F1 (test) | średnie F1 (CV) | najlepsze F1 | łączny czas [s] | zestawów na parę | wygrane pary |
|---|---|---|---|---|---|---|
| domyślne | 0.862 | – | 0.951 | 27 | 1.0 | 11 |
| random search | 0.902 | 0.915 | 0.959 | 771 | 20.0 | 16 |
| grid search | 0.900 | 0.912 | 0.954 | 404 | 14.6 | 11 |
| Optuna | 0.904 | 0.916 | 0.962 | 942 | 30.0 | 26 |

Najlepszy model: **TF-IDF znakowy + LogReg (Optuna)**, F1 = 0,962, accuracy = 0,990,
0 fałszywych alarmów i 11 przepuszczonych SMS-ów spamowych (na 149).

Mapa cieplna F1: `results/report/f1_heatmap.png`. Macierze pomyłek: `results/report/confusion_grid_<metoda>.png`
oraz `results/confusion_matrices/<metoda>/`.