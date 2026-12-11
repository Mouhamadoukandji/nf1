"""Schémas pandera : les règles que les données doivent respecter."""

import pandera.pandas as pa

from nf1.config import AGE_COLUMNS, BINARY_COLUMNS, INDEX_COLUMN, TARGET

# Données brutes, telles qu'elles sortent du fichier Excel : les 20 colonnes attendues, aucune autre
RAW_SCHEMA = pa.DataFrameSchema(
    {
        INDEX_COLUMN: pa.Column(int, unique=True),
        TARGET: pa.Column(int, pa.Check.isin([0, 1])),
        # Âges en années, entre 0 et 100 ; une valeur vide est autorisée
        **{col: pa.Column(float, pa.Check.in_range(0, 100), nullable=True) for col in AGE_COLUMNS},
        # Symptômes : 0 (absent) ou 1 (présent)
        **{col: pa.Column(int, pa.Check.isin([0, 1])) for col in BINARY_COLUMNS},
    },
    strict=True,
    name="nf1_brut",
)


def validate_raw(df):
    """Vérifie les données brutes. En cas de problème, l'erreur liste TOUTES les erreurs."""
    return RAW_SCHEMA.validate(df, lazy=True)




# Table propre : mêmes règles, sans "Unnamed: 0", aucune autre colonne, aucune ligne en double
CLEAN_SCHEMA = pa.DataFrameSchema(
    {col: rule for col, rule in RAW_SCHEMA.columns.items() if col != INDEX_COLUMN},
    strict=True,
    checks=pa.Check(lambda df: ~df.duplicated(), error="ligne en double"),
    name="nf1_propre",
)


def validate_clean(df):
    """Vérifie la table propre. En cas de problème, l'erreur liste TOUTES les erreurs."""
    return CLEAN_SCHEMA.validate(df, lazy=True)