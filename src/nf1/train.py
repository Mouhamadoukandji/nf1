"""Entraînement des 3 modèles, comme dans les notebooks.

Pour chaque modèle : même Pipeline, même grille, même validation imbriquée 5 x 5, F1 macro.
Lancement : uv run python -m nf1.train
"""

import warnings

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from nf1.config import RESULTS_DIR, SEED
from nf1.data import clean, split_data
from nf1.evaluation import cv, metriques
from nf1.preprocessing import prepro

# scikit-learn 1.10 annonce que "C" sera remplacé par "alpha" dans LogisticRegression.
# On garde "C" pour retrouver exactement les résultats des notebooks.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

# Les 3 modèles et leurs grilles, recopiés des notebooks
MODELES = {
    "logreg": (
        LogisticRegression(class_weight="balanced", max_iter=1000),
        {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    ),
    "svm": (
        SVC(class_weight="balanced"),
        [
            {"model__kernel": ["linear"], "model__C": [0.01, 0.1, 1, 10]},
            {
                "model__kernel": ["rbf"],
                "model__C": [0.1, 1, 10, 100],
                "model__gamma": ["scale", 0.01, 0.1],
            },
        ],
    ),
    "ranfo": (
        RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        {"model__max_depth": [3, 5, 7], "model__min_samples_leaf": [1, 5, 10]},
    ),
}


def entrainer(nom, X_train, y_train):
    """Validation imbriquée 5 x 5 puis modèle final choisi par GridSearchCV."""
    modele, grille = MODELES[nom]
    pipe = Pipeline([("prétraitement", prepro), ("model", modele)])
    recherche = GridSearchCV(pipe, grille, cv=cv, scoring="f1_macro", n_jobs=-1)

    # Boucle externe : performance sur des patients jamais vus
    scores = cross_validate(recherche, X_train, y_train, cv=cv, scoring=metriques, n_jobs=-1)

    # Modèle final : meilleurs hyperparamètres sur tout l'entraînement
    recherche.fit(X_train, y_train)
    return pd.DataFrame(scores), recherche.best_estimator_, recherche.best_params_


def main():
    X, y = clean()
    X_train, _, y_train, _ = split_data(X, y)
    RESULTS_DIR.mkdir(exist_ok=True)

    for nom in MODELES:
        scores, _, params = entrainer(nom, X_train, y_train)
        scores.to_csv(RESULTS_DIR / f"{nom}.csv", index=False)
        f1 = scores["test_f1_macro"]
        print(f"{nom:7s} F1 macro = {f1.mean():.2f} ± {f1.std(ddof=0):.2f}   {params}")


if __name__ == "__main__":
    main()
