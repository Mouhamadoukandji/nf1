"""Entraînement des modèles du projet, suivi avec MLflow.

Chaque modèle : même Pipeline, même grille, validation imbriquée 5 x 5, F1 macro.
Un run MLflow par modèle, dans l'expérience "nf1-case-type".
Le meilleur modèle (hors baselines) est enregistré sous "nf1-classifier"
puis évalué UNE SEULE FOIS sur le jeu de test.
Lancement : uv run python -m nf1.train
"""

import warnings

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from nf1.config import (
    MLFLOW_ARTIFACTS,
    MLFLOW_EXPERIMENT,
    MLFLOW_MODEL_NAME,
    MLFLOW_URI,
    SEED,
)
from nf1.data import clean, split_data
from nf1.evaluation import cv, metriques
from nf1.preprocessing import prepro

# scikit-learn 1.10 annonce que "C" sera remplacé par "alpha" dans LogisticRegression.
# On garde "C" pour retrouver exactement les résultats des notebooks.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
# Message d'information de MLflow sur les colonnes entières : sans effet ici
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

# MLflow enregistre les modèles au format skops, qui refuse par défaut certains types.
# On les autorise : c'est nous qui créons ces modèles, ils ne viennent pas de l'extérieur.
TYPES_DE_CONFIANCE = ["numpy.dtype", "sklearn.tree._tree.Tree"]

# nom du run : (modèle, grille d'hyperparamètres ; None = pas de recherche)
# Uniquement les modèles du code d'origine : les 2 baselines de comparaison_finale
# et les 3 modèles des notebooks, avec les mêmes grilles.
CONFIGS = {
    "baseline_most_frequent": (DummyClassifier(strategy="most_frequent"), None),
    "baseline_stratified": (DummyClassifier(strategy="stratified", random_state=SEED), None),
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
    """Validation imbriquée 5 x 5, puis modèle final sur tout l'entraînement."""
    modele, grille = CONFIGS[nom]
    pipe = Pipeline([("prétraitement", prepro), ("model", modele)])
    if grille is not None:
        pipe = GridSearchCV(pipe, grille, cv=cv, scoring="f1_macro", n_jobs=-1)

    # Boucle externe : performance sur des patients jamais vus
    scores = pd.DataFrame(
        cross_validate(pipe, X_train, y_train, cv=cv, scoring=metriques, n_jobs=-1)
    )

    # Modèle final : meilleurs hyperparamètres sur tout l'entraînement
    pipe.fit(X_train, y_train)
    if grille is None:
        return scores, pipe, {}
    return scores, pipe.best_estimator_, pipe.best_params_


def evaluer_sur_test(modele, X_test, y_test):
    """Évaluation unique sur le jeu de test (patients jamais utilisés jusqu'ici)."""
    y_pred = modele.predict(X_test)
    if hasattr(modele, "predict_proba"):
        y_score = modele.predict_proba(X_test)[:, 1]
    else:
        y_score = modele.decision_function(X_test)
    return {
        "test_f1_macro": f1_score(y_test, y_pred, average="macro"),
        "test_recall": recall_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred, zero_division=0),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_score),
    }


def main():
    X, y = clean()
    X_train, X_test, y_train, y_test = split_data(X, y)

    mlflow.set_tracking_uri(MLFLOW_URI)
    # Les modèles sont rangés dans mlruns/ à la racine du projet, d'où qu'on lance le script
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    resultats = {}
    for nom in CONFIGS:
        scores, modele_final, params = entrainer(nom, X_train, y_train)
        with mlflow.start_run(run_name=nom) as run:
            mlflow.log_params({"config": nom, "validation": "imbriquee 5x5", **params})
            for m in metriques:
                mlflow.log_metric(m, scores[f"test_{m}"].mean())
                mlflow.log_metric(f"{m}_std", scores[f"test_{m}"].std(ddof=0))
            info = mlflow.sklearn.log_model(
                modele_final,
                name="model",
                input_example=X_train.head(3).astype("float64"),
                skops_trusted_types=TYPES_DE_CONFIANCE,
            )
        f1 = scores["test_f1_macro"]
        resultats[nom] = (f1.mean(), run.info.run_id, info.model_uri, modele_final)
        print(f"{nom:24s} F1 macro = {f1.mean():.2f} ± {f1.std(ddof=0):.2f}   {params}")

    # Meilleur modèle : plus haut F1 macro en validation imbriquée.
    # Les baselines servent de point de comparaison, ce ne sont pas des candidats.
    candidats = {nom: r for nom, r in resultats.items() if not nom.startswith("baseline")}
    meilleur = max(candidats, key=lambda nom: candidats[nom][0])
    _, run_id, model_uri, modele = candidats[meilleur]

    # Jeu de test : ouvert UNE SEULE FOIS, pour ce modèle uniquement
    scores_test = evaluer_sur_test(modele, X_test, y_test)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(scores_test)
    mlflow.register_model(model_uri, MLFLOW_MODEL_NAME)

    print(f"\nModèle retenu : {meilleur}, enregistré sous « {MLFLOW_MODEL_NAME} »")
    for m, v in scores_test.items():
        print(f"  {m:15s} = {v:.2f}")


if __name__ == "__main__":
    main()
