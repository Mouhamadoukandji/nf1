import pandas as pd
import pandera.errors as pe
import pytest

from nf1.config import AGE_COLUMNS, BINARY_COLUMNS, DATA_RAW, INDEX_COLUMN, TARGET
from nf1.validate import validate_clean, validate_raw


@pytest.fixture
def raw():
    return pd.read_excel(DATA_RAW)


@pytest.fixture
def clean(raw):
    return raw.drop(columns=[INDEX_COLUMN]).drop_duplicates().reset_index(drop=True)


def failing_columns(err):
    return set(err.value.failure_cases["column"])


def test_raw_valid_data_accepted(raw):
    pd.testing.assert_frame_equal(validate_raw(raw), raw)


def test_raw_missing_age_accepted(raw):
    raw.loc[0, AGE_COLUMNS] = None
    validate_raw(raw)


@pytest.mark.parametrize("value", [0.0, 100.0])
def test_raw_age_bounds_accepted(raw, value):
    raw.loc[0, "Age at First Diagnosis"] = value
    validate_raw(raw)


@pytest.mark.parametrize(
    "column, bad_value",
    [
        ("Age of Mother", -5.0),
        ("Age of Father", 150.0),
        ("Age at First Diagnosis", 100.5),
        (TARGET, 2),
        (TARGET, -1),
        ("Hamartoma", 3),
        ("Café au lait (CLS)", 2),
    ],
)
def test_raw_out_of_range_rejected(raw, column, bad_value):
    raw.loc[0, column] = bad_value
    with pytest.raises(pe.SchemaErrors) as err:
        validate_raw(raw)
    assert failing_columns(err) == {column}


@pytest.mark.parametrize("column", [TARGET, BINARY_COLUMNS[0]])
def test_raw_missing_value_rejected(raw, column):
    raw[column] = raw[column].astype(float)
    raw.loc[0, column] = None
    with pytest.raises(pe.SchemaErrors) as err:
        validate_raw(raw)
    assert column in failing_columns(err)


def test_raw_float_binary_rejected(raw):
    raw["Hamartoma"] = raw["Hamartoma"].astype(float)
    with pytest.raises(pe.SchemaErrors) as err:
        validate_raw(raw)
    assert failing_columns(err) == {"Hamartoma"}


@pytest.mark.parametrize("column", [INDEX_COLUMN, TARGET, "Age of Mother", "Hamartoma"])
def test_raw_missing_column_rejected(raw, column):
    with pytest.raises(pe.SchemaErrors):
        validate_raw(raw.drop(columns=[column]))


def test_raw_lists_all_errors(raw):
    raw.loc[0, "Age of Mother"] = -5.0
    raw.loc[1, TARGET] = 2
    with pytest.raises(pe.SchemaErrors) as err:
        validate_raw(raw)
    assert failing_columns(err) == {"Age of Mother", TARGET}


def test_raw_extra_column_rejected(raw):
    with pytest.raises(pe.SchemaErrors):
        validate_raw(raw.assign(extra=1))


def test_raw_duplicate_index_rejected(raw):
    raw.loc[1, INDEX_COLUMN] = raw.loc[0, INDEX_COLUMN]
    with pytest.raises(pe.SchemaErrors):
        validate_raw(raw)


def test_clean_valid_data_accepted(clean):
    pd.testing.assert_frame_equal(validate_clean(clean), clean)


def test_clean_index_column_rejected(raw):
    with pytest.raises(pe.SchemaErrors):
        validate_clean(raw)


def test_clean_extra_column_rejected(clean):
    with pytest.raises(pe.SchemaErrors):
        validate_clean(clean.assign(extra=1))


def test_clean_duplicate_rejected(clean):
    with pytest.raises(pe.SchemaErrors):
        validate_clean(pd.concat([clean, clean.iloc[[0]]], ignore_index=True))


@pytest.mark.parametrize(
    "column, bad_value", [("Age of Mother", -5.0), (TARGET, 2), ("Hamartoma", 3)]
)
def test_clean_out_of_range_rejected(clean, column, bad_value):
    clean.loc[0, column] = bad_value
    with pytest.raises(pe.SchemaErrors) as err:
        validate_clean(clean)
    assert failing_columns(err) == {column}
