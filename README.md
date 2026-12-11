# Classification des cas de neurofibromatose de type 1 (NF1)

**Question :** les symptômes d'un patient permettent-ils de savoir si sa NF1 est **familiale** (héritée d'un parent) ou **sporadique** (mutation nouvelle) ?

**Réponse courte :** non. Aucun des trois modèles testés ne fait mieux que le hasard.

Projet de fouille de données — Master 2 SID, Aix-Marseille Université.
Auteurs : **SECK Idrissa** et **KANDJI Mouhamadou Falilou**.

---

## Les données

- Source : [UCI — Neurofibromatosis Type 1; Clinical Symptoms of Familial and Sporadic Cases](https://archive.ics.uci.edu/dataset/1162/neurofibromatosis+type+1+clinical+symptoms+of+familial+and+sporadic+cases)
- 296 patients : 161 sporadiques (0) et 135 familiaux (1)
- 18 variables : 3 âges (mère, père, premier diagnostic) et 15 variables binaires (symptômes)
- Aucun identifiant de famille dans les données

Le fichier de données est fourni dans le dépôt :

```
data/raw/dataset-uci.xlsx
```

---
## Organisation du dépôt

```
nf1/
├── src/nf1/                 code commun (paquet Python)
│   ├── config.py            chemins, graine (42), part du test (0,2), colonnes d'âge
│   ├── data.py              chargement, X / y, découpage train / test (80 / 20)
│   ├── preprocessing.py     imputation des âges (médiane) + standardisation
│   └── evaluation.py        métriques et découpages de la validation croisée
├── notebooks/
│   ├── exploration.ipynb          analyse des données
│   ├── logreg.ipynb               régression logistique
│   ├── svm.ipynb                  SVM
│   ├── random_forest.ipynb        forêt aléatoire
│   └── comparaison_finale.ipynb   baselines, choix du modèle, évaluation sur le test
├── tests/                   tests automatiques (pytest)
├── data/raw/                données brutes (UCI)
├── results/                 scores de chaque modèle (fichiers .csv) et figures
├── rapport/                 rapport final
├── pyproject.toml           description du projet et liste des paquets
├── uv.lock                  versions exactes des paquets
└── .python-version          version de Python (3.12)
```

---
## Installation

Il faut [uv](https://docs.astral.sh/uv/). Ensuite, trois commandes :

```bash
git clone https://github.com/Mouhamadoukandji/nf1.git
cd nf1
uv sync
```

`uv sync` installe Python 3.12 et tous les paquets, aux versions exactes de `uv.lock`.

---
## Lancer le projet

Ouvrez les notebooks avec le kernel `.venv` créé par `uv sync`, et exécutez-les **dans l'ordre** :

1. `logreg`, `svm`, `random_forest` : chaque notebook enregistre ses scores et son meilleur modèle dans `results/`.
2. `comparaison_finale` : il relit ces scores, choisit le meilleur modèle et l'évalue une seule fois sur le jeu de test.

Pour lancer les tests :

```bash
uv run pytest
```
---

## Méthode, en bref

- **Découpage stratifié** : 80 % entraînement, 20 % test, même proportion de familiaux partout.
- **Pas de fuite de données** : l'imputation et la standardisation sont dans un `Pipeline`, donc apprises uniquement sur les données d'entraînement.
- **Validation croisée imbriquée stratifiée** : la boucle interne (5 plis) choisit les hyperparamètres, la boucle externe (5 plis répétés 3 fois) mesure la performance sur des patients jamais vus.
- **Jeu de test** : utilisé une seule fois, pour le modèle choisi.
- **Métrique principale** : F1 macro (les deux classes comptent autant). On rapporte aussi l'AUC.

---

## Résultats

Validation croisée imbriquée sur les 236 patients d'entraînement (moyenne ± écart-type sur 15 mesures).

| Modèle | F1 macro | AUC |
|---|---|---|
| Baseline « toujours sporadique » | à mettre à jour | à mettre à jour |
| Baseline « hasard » | à mettre à jour | à mettre à jour |
| Régression logistique | à mettre à jour | à mettre à jour |
| SVM | à mettre à jour | à mettre à jour |
| Forêt aléatoire | à mettre à jour | à mettre à jour |

Modèle retenu, évalué une fois sur le jeu de test (60 patients) : à mettre à jour.

**Lecture :** les trois modèles sont au niveau du hasard (AUC autour de 0,5). Les hyperparamètres choisis changent d'un pli à l'autre, signe qu'aucun réglage n'est meilleur qu'un autre.

---

## Écarts avec le plan de validation

| Prévu dans le plan | Fait dans le code | Pourquoi |
|---|---|---|
| Optimisation sur la PR-AUC | F1 macro | à compléter |
| Seuil de décision réglé sur l'entraînement | Seuil par défaut (0,5) | à compléter |
| Intervalle de confiance bootstrap sur le test | Non fait | à compléter |
| Tests de Wilcoxon et de McNemar | Non faits | à compléter |
| Interprétation par SHAP ou LIME | Non faite | à compléter |
| Familles gardées entières d'un seul côté | Impossible | Les données n'ont aucun identifiant de famille |

---

## Conclusion

Dans ces données, les symptômes ne distinguent pas les cas familiaux des cas sporadiques. C'est cohérent avec la biologie : dans les deux cas, c'est le même gène qui est touché. Le caractère familial se détermine par l'histoire familiale et le test génétique, pas par les symptômes.

**Limites :** 296 patients seulement, âge du patient au moment de l'examen absent, définition du caractère « familial » non documentée dans la source, aucun identifiant de famille.

Référence : Sharafi et al., *A machine learning approach for predicting familial and sporadic disease cases based on clinical symptoms*, Türk Hijyen ve Deneysel Biyoloji Dergisi, 2025.    