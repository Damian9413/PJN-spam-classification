# Moduł odpowiedzialny za dobór hiperparametrów: random search i grid search.
# Oba działają WYŁĄCZNIE na zbiorze uczącym, przez 5-krotną walidację krzyżową.
#
# Nazwy parametrów mają postać "<krok_pipeline>__<parametr>", np.:
#   "classifier__C"         -> parametr C klasyfikatora
#   "vectorizer__min_df"    -> parametr min_df wektoryzatora
# Dzięki temu jednym strojeniem dobieramy naraz wektoryzator i klasyfikator.

from scipy.stats import loguniform, randint
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
CV_FOLDS = 5               # 5-krotna walidacja krzyżowa
RANDOM_SEARCH_ITER = 20    # random search: stały budżet 20 losowych zestawów na parę
SCORING = "f1"             # kryterium wyboru: F1 dla klasy spam (nie accuracy!)

# ---------------------------------------------------------------------------
# GRID SEARCH: małe siatki, sprawdzana jest KAŻDA kombinacja
# ---------------------------------------------------------------------------

# Parametry wektoryzatora (dla reprezentacji rzadkich)
VECTORIZER_GRID = {
    "BoW": {
        "vectorizer__min_df": [1, 2],
        "vectorizer__ngram_range": [(1, 1), (1, 2)],
    },
    "TF-IDF": {
        "vectorizer__min_df": [1, 2],
        "vectorizer__ngram_range": [(1, 1), (1, 2)],
    },
    # TF-IDF znakowy: ngram_range to długości n-gramów ZNAKÓW, nie słów
    "TF-IDF-char": {
        "vectorizer__min_df": [1, 2],
        "vectorizer__ngram_range": [(2, 4), (3, 5)],
    },
}

# Parametry klasyfikatorów
CLASSIFIER_GRID = {
    "NaiveBayes": {"classifier__alpha": [0.01, 0.1, 0.5, 1.0]},     # siła wygładzania
    "LogReg": {"classifier__C": [0.1, 1, 10, 100]},                 # C = odwrotność siły regularyzacji
    "LinearSVC": {"classifier__C": [0.01, 0.1, 1, 10]},
    "SVC_RBF": {
        "classifier__C": [1, 10, 100],
        "classifier__gamma": ["scale", 0.1, 1],                      # zasięg wpływu jednego punktu
    },
    "RandomForest": {
        "classifier__n_estimators": [100, 300],                      # liczba drzew
        "classifier__max_depth": [None, 50],                         # maks. głębokość drzewa
    },
    "kNN": {
        "classifier__n_neighbors": [3, 5, 11],                       # k = liczba sąsiadów
        "classifier__weights": ["uniform", "distance"],              # bliżsi sąsiedzi ważniejsi?
        "classifier__metric": ["euclidean", "cosine"],               # miara odległości
    },
    "ExtraTrees": {
        "classifier__n_estimators": [100, 300],
        "classifier__max_depth": [None, 50],
    },
}

# Dla reprezentacji gęstych Naive Bayes to GaussianNB, który ma inny parametr:
# var_smoothing = ile dodać do wariancji cech (wygładzanie, chroni przed dzieleniem przez ~0)
DENSE_CLASSIFIER_GRID = {
    "NaiveBayes": {"classifier__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
}

# ---------------------------------------------------------------------------
# RANDOM SEARCH: szerokie zakresy, z których losujemy RANDOM_SEARCH_ITER zestawów
# loguniform(a, b): losuje równomiernie w skali logarytmicznej, czyli tak samo
#   często z przedziału 0.01-0.1 jak z 10-100 (dobre dla C i alpha)
# randint(a, b): losowa liczba całkowita z przedziału [a, b)
# ---------------------------------------------------------------------------

VECTORIZER_DISTRIBUTIONS = {
    "BoW": {
        "vectorizer__min_df": randint(1, 5),
        "vectorizer__ngram_range": [(1, 1), (1, 2)],
    },
    "TF-IDF": {
        "vectorizer__min_df": randint(1, 5),
        "vectorizer__ngram_range": [(1, 1), (1, 2)],
    },
    "TF-IDF-char": {
        "vectorizer__min_df": randint(1, 5),
        "vectorizer__ngram_range": [(2, 4), (3, 5), (2, 5)],
    },
}

CLASSIFIER_DISTRIBUTIONS = {
    "NaiveBayes": {"classifier__alpha": loguniform(1e-3, 1)},
    "LogReg": {"classifier__C": loguniform(1e-2, 1e3)},
    # Górna granica 10 (jak w siatce): przy C > 10 LinearSVC na BoW nie zbiegał się
    "LinearSVC": {"classifier__C": loguniform(1e-3, 1e1)},
    "SVC_RBF": {
        "classifier__C": loguniform(1e-1, 1e3),
        "classifier__gamma": loguniform(1e-3, 1e1),
    },
    "RandomForest": {
        "classifier__n_estimators": randint(100, 400),
        "classifier__max_depth": [None, 20, 50, 100],
        "classifier__min_samples_leaf": randint(1, 4),
    },
    "kNN": {
        "classifier__n_neighbors": randint(1, 31),
        "classifier__weights": ["uniform", "distance"],
        "classifier__metric": ["euclidean", "cosine"],
    },
    "ExtraTrees": {
        "classifier__n_estimators": randint(100, 400),
        "classifier__max_depth": [None, 20, 50, 100],
        "classifier__min_samples_leaf": randint(1, 4),
    },
}


DENSE_CLASSIFIER_DISTRIBUTIONS = {
    "NaiveBayes": {"classifier__var_smoothing": loguniform(1e-10, 1e-2)},
}


def get_search_space(method: str, rep_name: str, clf_name: str, dense: bool) -> dict:
    """Łączy przestrzeń parametrów wektoryzatora i klasyfikatora w jeden słownik.

    Dla reprezentacji gęstych wektoryzatora nie stroimy (wektory liczymy raz,
    przed strojeniem), więc VECTORIZER_* nie ma dla nich wpisów.
    """
    if method == "grid":
        vectorizer_space = VECTORIZER_GRID.get(rep_name, {})
        classifier_space = CLASSIFIER_GRID[clf_name]
        if dense:
            classifier_space = DENSE_CLASSIFIER_GRID.get(clf_name, classifier_space)
    else:
        vectorizer_space = VECTORIZER_DISTRIBUTIONS.get(rep_name, {})
        classifier_space = CLASSIFIER_DISTRIBUTIONS[clf_name]
        if dense:
            classifier_space = DENSE_CLASSIFIER_DISTRIBUTIONS.get(clf_name, classifier_space)
    return {**vectorizer_space, **classifier_space}
    # {**a, **b} = nowy słownik ze wszystkimi kluczami z a i b


def build_search(method: str, pipeline: Pipeline, rep_name: str, clf_name: str, dense: bool):
    """Tworzy obiekt GridSearchCV albo RandomizedSearchCV dla danego pipeline'u."""
    # StratifiedKFold: każdy z 5 foldów ma te same proporcje spam/ham
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    space = get_search_space(method, rep_name, clf_name, dense)

    if method == "grid":
        return GridSearchCV(pipeline, space, cv=cv, scoring=SCORING, n_jobs=-1)
    if method == "random":
        return RandomizedSearchCV(
            pipeline, space, n_iter=RANDOM_SEARCH_ITER, cv=cv, scoring=SCORING,
            n_jobs=-1, random_state=RANDOM_STATE,
        )
    raise ValueError(f"Nieznana metoda strojenia: {method}")