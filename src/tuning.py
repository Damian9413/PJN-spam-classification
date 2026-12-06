# Moduł odpowiedzialny za dobór hiperparametrów: random search, grid search i Optuna.
# Wszystkie działają WYŁĄCZNIE na zbiorze uczącym, przez 5-krotną walidację krzyżową.
#
# Nazwy parametrów mają postać "<krok_pipeline>__<parametr>", np.:
#   "classifier__C"         -> parametr C klasyfikatora
#   "vectorizer__min_df"    -> parametr min_df wektoryzatora
# Dzięki temu jednym strojeniem dobieramy naraz wektoryzator i klasyfikator.

import optuna
from scipy.stats import loguniform, randint, rv_discrete
from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)   # bez komunikatu po każdej próbie

RANDOM_STATE = 42
CV_FOLDS = 5               # 5-krotna walidacja krzyżowa
RANDOM_SEARCH_ITER = 20    # random search: stały budżet 20 losowych zestawów na parę
OPTUNA_TRIALS = 30         # Optuna: 30 prób na parę (polecenie: 30-50)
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
    Optuna korzysta z TYCH SAMYCH zakresów co random search — różni się tylko
    sposób wybierania kolejnych punktów, więc porównanie metod jest uczciwe.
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


# ---------------------------------------------------------------------------
# OPTUNA: zamiast losować niezależnie, sampler TPE (Tree-structured Parzen
# Estimator) uczy się z poprzednich prób, które obszary przestrzeni dają wysokie
# F1, i częściej próbuje w ich pobliżu.
# ---------------------------------------------------------------------------

def _suggest(trial: optuna.Trial, name: str, dist):
    """Zamienia rozkład z random search na odpowiednie wywołanie trial.suggest_*."""
    if isinstance(dist, list):
        # Lista wartości -> wybór kategoryczny. Optuna przyjmuje tylko proste typy
        # (str, int, None...), a my mamy też krotki, np. ngram_range=(1, 2),
        # więc wybieramy po tekstowej postaci wartości i zamieniamy z powrotem.
        choices = [repr(value) for value in dist]
        picked = trial.suggest_categorical(name, choices)
        return dist[choices.index(picked)]

    low, high = dist.support()   # zakres rozkładu scipy
    if isinstance(dist.dist, rv_discrete):          # randint(a, b) -> liczby całkowite a..b-1
        return trial.suggest_int(name, int(low), int(high))
    return trial.suggest_float(name, low, high, log=True)   # loguniform -> skala log


class OptunaSearch:
    """Strojenie Optuną z interfejsem jak GridSearchCV / RandomizedSearchCV.

    Po fit() ma te same pola: best_score_, best_params_, best_estimator_,
    cv_results_["params"], więc reszta programu (experiment.py) się nie zmienia.
    """

    def __init__(self, pipeline: Pipeline, space: dict, cv, n_trials: int = OPTUNA_TRIALS):
        self.pipeline = pipeline
        self.space = space
        self.cv = cv
        self.n_trials = n_trials

    def fit(self, X, y):
        def objective(trial: optuna.Trial) -> float:
            params = {name: _suggest(trial, name, dist) for name, dist in self.space.items()}
            trial.set_user_attr("params", params)       # prawdziwe wartości (z krotkami)
            model = clone(self.pipeline).set_params(**params)
            # ta sama 5-krotna CV i to samo kryterium (F1) co w pozostałych metodach
            scores = cross_val_score(model, X, y, cv=self.cv, scoring=SCORING, n_jobs=-1)
            return scores.mean()

        sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)   # powtarzalność
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials)

        self.study_ = study
        self.best_score_ = study.best_value
        self.best_params_ = study.best_trial.user_attrs["params"]
        self.cv_results_ = {"params": [t.user_attrs["params"] for t in study.trials]}
        # refit: najlepszy zestaw uczymy jeszcze raz na CAŁYM zbiorze uczącym
        self.best_estimator_ = clone(self.pipeline).set_params(**self.best_params_)
        self.best_estimator_.fit(X, y)
        return self


def build_search(method: str, pipeline: Pipeline, rep_name: str, clf_name: str, dense: bool):
    """Tworzy obiekt GridSearchCV, RandomizedSearchCV albo OptunaSearch dla pipeline'u."""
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
    if method == "optuna":
        return OptunaSearch(pipeline, space, cv=cv, n_trials=OPTUNA_TRIALS)
    raise ValueError(f"Nieznana metoda strojenia: {method}")