from sklearn.model_selection import StratifiedKFold


metriques = ["f1_macro", "recall", "precision", "accuracy", "roc_auc"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
