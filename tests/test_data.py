import pytest

from nf1.config import AGE_COLUMNS, INDEX_COLUMN, TARGET
from nf1.data import clean, load_raw, split_data

# load_raw


def test_load_raw_order():
    cols_age, cols_bin = load_raw()
    assert cols_age == AGE_COLUMNS
    assert not set(cols_bin) & set(AGE_COLUMNS)


def test_load_raw_covers_all_columns():
    cols_age, cols_bin = load_raw()
    X, _ = clean()
    assert set(cols_age) | set(cols_bin) == set(X.columns)


def test_binary_columns():
    _, cols_bin = load_raw()
    X, _ = clean()
    assert X[cols_bin].notna().all().all()
    assert X[cols_bin].isin([0, 1]).all().all()


# clean


def test_clean_drops_target_and_index():
    X, _ = clean()
    assert TARGET not in X.columns
    assert INDEX_COLUMN not in X.columns


def test_clean_binary_target():
    X, y = clean()
    assert set(y.unique()) == {0, 1}
    assert len(X) == len(y)


# split_data


def test_split_disjoint():
    X, y = clean()
    X_train, X_test, _, _ = split_data(X, y)
    assert not set(X_train.index) & set(X_test.index)
    assert len(X_train) + len(X_test) == len(X)


def test_split_sizes():
    X, y = clean()
    _, X_test, _, _ = split_data(X, y)
    assert len(X_test) == pytest.approx(0.2 * len(X), abs=1)


def test_split_stratified():
    X, y = clean()
    _, _, y_train, y_test = split_data(X, y)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)


def test_split_reproducible():
    X, y = clean()
    X_train_1, X_test_1, _, _ = split_data(X, y)
    X_train_2, X_test_2, _, _ = split_data(X, y)
    assert X_train_1.index.equals(X_train_2.index)
    assert X_test_1.index.equals(X_test_2.index)
