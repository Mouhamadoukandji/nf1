import pandas as pd
import pandera.errors as pe
import pytest

from nf1.config import AGE_COLUMNS, BINARY_COLUMNS, DATA_RAW, INDEX_COLUMN, TARGET
from nf1.pipeline import run


@pytest.fixture
def raw():
    return pd.read_excel(DATA_RAW)


def failing_columns(err):
    return set(err.value.failure_cases["column"])


def write_excel(df, tmp_path):
    path = tmp_path / "raw.xlsx"
    df.to_excel(path, index=False)
    return path



def test_pipeline_writes_to_tmp_path(tmp_path):
    out = tmp_path / "nf1_clean.parquet"
    clean = run(out_path=out)

    assert out.exists()
    pd.testing.assert_frame_equal(pd.read_parquet(out), clean)


def test_clean_table_content(tmp_path, raw):
    clean = run(out_path=tmp_path / "nf1_clean.parquet")

    assert list(clean.columns) == [c for c in raw.columns if c != INDEX_COLUMN]
    assert not clean.duplicated().any()
    assert clean[TARGET].isin([0, 1]).all()
    assert clean[BINARY_COLUMNS].isin([0, 1]).all().all()
    ages = clean[AGE_COLUMNS]
    assert ((ages >= 0) & (ages <= 100) | ages.isna()).all().all()


def test_pipeline_keeps_all_rows(tmp_path, raw):
    clean = run(out_path=tmp_path / "nf1_clean.parquet")
    pd.testing.assert_frame_equal(clean, raw.drop(columns=[INDEX_COLUMN]))


def test_pipeline_removes_duplicates(tmp_path, raw):
    duplicate = raw.iloc[[0]].copy()
    duplicate[INDEX_COLUMN] = raw[INDEX_COLUMN].max() + 1
    raw_path = write_excel(pd.concat([raw, duplicate], ignore_index=True), tmp_path)

    clean = run(raw_path=raw_path, out_path=tmp_path / "nf1_clean.parquet")
    assert len(clean) == len(raw)


def test_two_runs_identical(tmp_path):
    out_1 = tmp_path / "run1.parquet"
    out_2 = tmp_path / "run2.parquet"
    run(out_path=out_1)
    run(out_path=out_2)

    pd.testing.assert_frame_equal(pd.read_parquet(out_1), pd.read_parquet(out_2))



@pytest.mark.parametrize(
    "column, bad_value",
    [
        ("Age of Mother", -5.0),
        ("Age of Father", 150.0),
        (TARGET, 2),
        ("Hamartoma", 3),
    ],
)
def test_pipeline_invalid_data_writes_nothing(tmp_path, raw, column, bad_value):
    raw.loc[0, column] = bad_value
    raw_path = write_excel(raw, tmp_path)
    out = tmp_path / "nf1_clean.parquet"

    with pytest.raises(pe.SchemaErrors) as err:
        run(raw_path=raw_path, out_path=out)
    assert failing_columns(err) == {column}
    assert not out.exists()


def test_pipeline_missing_column_writes_nothing(tmp_path, raw):
    raw_path = write_excel(raw.drop(columns=["Hamartoma"]), tmp_path)
    out = tmp_path / "nf1_clean.parquet"

    with pytest.raises(pe.SchemaErrors):
        run(raw_path=raw_path, out_path=out)
    assert not out.exists()
