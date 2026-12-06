# Moduł z klasyfikatorami.
# Każdy wpis to funkcja, która dostaje informację, czy dane są gęste,
# i zwraca NOWY, nienauczony klasyfikator.

from typing import Callable

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, MultinomialNB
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
    return LinearSVC(class_weight="balanced")


def build_svc_rbf(dense: bool):
    """SVM z jądrem RBF: granica może być zakrzywiona."""
    return SVC(kernel="rbf", class_weight="balanced")


def build_random_forest(dense: bool):
    """Las losowy: wiele drzew decyzyjnych głosuje nad wynikiem."""
    # n_jobs=-1: użyj wszystkich rdzeni procesora
    return RandomForestClassifier(
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )


# Rejestr klasyfikatorów: nazwa -> funkcja budująca
CLASSIFIERS: dict[str, Callable[[bool], object]] = {
    "NaiveBayes": build_naive_bayes,
    "LogReg": build_logreg,
    "LinearSVC": build_linear_svc,
    "SVC_RBF": build_svc_rbf,
    "RandomForest": build_random_forest,
}
