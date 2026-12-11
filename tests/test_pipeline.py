import pandas as pd
import pandera.errors as pe
import pytest

from nf1.config import DATA_RAW, INDEX_COLUMN, TARGET
from nf1.pipeline import run
from nf1.validate import validate_clean, validate_raw


@pytest.fixture
def raw():
    return pd.read_excel(DATA_RAW)


def failing_columns(err):
    return set(err.value.failure_cases["column"])


def write_excel(df, tmp_path):
    path = tmp_path / "raw.xlsx"
    df.to_excel(path, index=False)
    return path



def test_valid_data_accepted(raw):
    validate_raw(raw)


def test_negative_age_rejected(raw):
    raw.loc[0, "Age of Mother"] = -5.0
    with pytest.raises(pe.SchemaErrors) as err:
        validate_raw(raw)
    # refusé pour la bonne raison : seule la colonne abîmée est signalée
    assert failing_columns(err) == {"Age of Mother"}


def test_target_2_rejected(raw):
    raw.loc[0, TARGET] = 2
    with pytest.raises(pe.SchemaErrors) as err:
        validate_raw(raw)
    assert failing_columns(err) == {TARGET}



def test_pipeline_writes_to_tmp_path(tmp_path):
    out = tmp_path / "nf1_clean.parquet"
    clean = run(out_path=out)

    assert out.exists()
    reloaded = pd.read_parquet(out)
    pd.testing.assert_frame_equal(reloaded, clean)
    validate_clean(reloaded)
    assert INDEX_COLUMN not in reloaded.columns
    assert not reloaded.duplicated().any()


def test_pipeline_removes_duplicates(tmp_path, raw):
    duplicate = raw.iloc[[0]].copy()
    duplicate[INDEX_COLUMN] = raw[INDEX_COLUMN].max() + 1
    raw_path = write_excel(pd.concat([raw, duplicate], ignore_index=True), tmp_path)

    clean = run(raw_path=raw_path, out_path=tmp_path / "nf1_clean.parquet")
    assert len(clean) == len(raw)


def test_pipeline_invalid_data_writes_nothing(tmp_path, raw):
    raw.loc[0, TARGET] = 2
    raw_path = write_excel(raw, tmp_path)
    out = tmp_path / "nf1_clean.parquet"

    with pytest.raises(pe.SchemaErrors) as err:
        run(raw_path=raw_path, out_path=out)
    assert failing_columns(err) == {TARGET}
    assert not out.exists()



def test_two_runs_identical(tmp_path):
    out_1 = tmp_path / "run1.parquet"
    out_2 = tmp_path / "run2.parquet"
    run(out_path=out_1)
    run(out_path=out_2)

    pd.testing.assert_frame_equal(pd.read_parquet(out_1), pd.read_parquet(out_2))
