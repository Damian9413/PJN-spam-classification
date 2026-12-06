# Moduł z klasyfikatorami.
# Każdy wpis to funkcja, która dostaje informację, czy dane są gęste,
# i zwraca NOWY, nienauczony klasyfikator.

from typing import Callable

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC

RANDOM_STATE = 42  # stałe ziarno dla modeli z losowością (RandomForest) = powtarzalne wyniki


def build_naive_bayes(dense: bool):
    """MultinomialNB dla zliczeń (BoW, TF-IDF), GaussianNB dla wektorów gęstych."""
    # MultinomialNB wymaga cech >= 0, a Word2Vec/Doc2Vec mają też wartości ujemne
    return GaussianNB() if dense else MultinomialNB()


def build_logreg(dense: bool):
    """Regresja logistyczna: ważona suma cech -> sigmoida -> P(spam)."""
    # class_weight="balanced": błąd na rzadkiej klasie (spam) kosztuje więcej
    return LogisticRegression(max_iter=1000, class_weight="balanced")


def build_linear_svc(dense: bool):
    """Liniowy SVM: prosta granica z jak największym marginesem między klasami."""
    # max_iter=20000: przy dużym C optymalizator potrzebuje więcej kroków, żeby się zbiec
    return LinearSVC(class_weight="balanced", max_iter=20000)


def build_svc_rbf(dense: bool):
    """SVM z jądrem RBF: granica może być zakrzywiona."""
    return SVC(kernel="rbf", class_weight="balanced")


def build_random_forest(dense: bool):
    """Las losowy: wiele drzew decyzyjnych głosuje nad wynikiem."""
    # Bez n_jobs=-1: równolegle liczy już samo strojenie (GridSearchCV),
    # a dwa poziomy równoległości naraz tylko spowalniają komputer
    return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE)


def build_knn(dense: bool):
    """k najbliższych sąsiadów: SMS dostaje klasę, która przeważa wśród k najbliższych
    wiadomości ze zbioru uczącego. Nic się nie "uczy" — zapamiętuje cały zbiór."""
    # Parametry domyślne sklearn: k=5, odległość euklidesowa. Metrykę (euklidesowa
    # albo kosinusowa) i k dobiera dopiero strojenie. kNN nie ma class_weight.
    return KNeighborsClassifier()


def build_extra_trees(dense: bool):
    """Extra Trees (Extremely Randomized Trees): jak las losowy, ale progi podziału
    w węzłach są losowane, a nie szukane optymalnie -> drzewa bardziej różnorodne."""
    return ExtraTreesClassifier(class_weight="balanced", random_state=RANDOM_STATE)


# Rejestr klasyfikatorów: nazwa -> funkcja budująca
CLASSIFIERS: dict[str, Callable[[bool], object]] = {
    "NaiveBayes": build_naive_bayes,
    "LogReg": build_logreg,
    "LinearSVC": build_linear_svc,
    "SVC_RBF": build_svc_rbf,
    "RandomForest": build_random_forest,
    "kNN": build_knn,
    "ExtraTrees": build_extra_trees,
}