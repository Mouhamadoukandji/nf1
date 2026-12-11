"""Schémas pandera : les règles que les données doivent respecter."""

import pandera.pandas as pa

from nf1.config import AGE_COLUMNS, BINARY_COLUMNS, INDEX_COLUMN, TARGET

# Données brutes, telles qu'elles sortent du fichier Excel : les 20 colonnes attendues
RAW_SCHEMA = pa.DataFrameSchema(
    {
        INDEX_COLUMN: pa.Column(int),
        TARGET: pa.Column(int, pa.Check.isin([0, 1])),
        # Âges en années, entre 0 et 100 ; une valeur vide est autorisée
        **{col: pa.Column(float, pa.Check.in_range(0, 100), nullable=True) for col in AGE_COLUMNS},
        # Symptômes : 0 (absent) ou 1 (présent)
        **{col: pa.Column(int, pa.Check.isin([0, 1])) for col in BINARY_COLUMNS},
    },
    name="nf1_brut",
)


def validate_raw(df):
    """Vérifie les données brutes. En cas de problème, l'erreur liste TOUTES les erreurs."""
    return RAW_SCHEMA.validate(df, lazy=True)