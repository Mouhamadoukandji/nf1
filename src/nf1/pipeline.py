"""Pipeline de données : lecture -> validation -> nettoyage -> validation -> Parquet.

Lancement : uv run python -m nf1.pipeline
"""

import logging
import sys

import pandas as pd
import pandera.errors as pe

from nf1.config import DATA_CLEAN, DATA_RAW, INDEX_COLUMN, TARGET
from nf1.validate import validate_clean, validate_raw

logger = logging.getLogger("nf1.pipeline")


def clean_table(df):
    """Retire la colonne d'index, supprime les doublons, met la cible en entier 0/1."""
    df = df.drop(columns=[INDEX_COLUMN]).drop_duplicates()
    df[TARGET] = df[TARGET].astype("int64")
    return df.reset_index(drop=True)


def run(raw_path=DATA_RAW, out_path=DATA_CLEAN):
    """Exécute tout le pipeline et renvoie la table propre."""
    raw = pd.read_excel(raw_path)
    validate_raw(raw)
    clean = clean_table(raw)
    validate_clean(clean)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(out_path, index=False)
    logger.info(
        "lu=%d lignes | valide=%d | propre=%d | écrit dans %s",
        len(raw),
        len(raw),
        len(clean),
        out_path,
    )
    return clean


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run()
    except pe.SchemaErrors as err:
        logger.error("Données invalides, rien n'a été écrit :\n%s", err.failure_cases)
        sys.exit(1)


if __name__ == "__main__":
    main()
