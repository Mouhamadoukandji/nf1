import pytest

from nf1.data import load_raw, clean, split_data


AGES = ["Age of Mother", "Age of Father", "Age at First Diagnosis"]


# load_raw

def test_load_raw_ordre():
    # load_raw renvoie (cols_age, cols_bin) dans cet ordre
    cols_age, cols_bin = load_raw()
    assert cols_age == AGES
    assert not set(cols_bin) & set(AGES)


def test_load_raw_toutes_les_colonnes():
    cols_age, cols_bin = load_raw()
    X, _ = clean()
    assert set(cols_age) | set(cols_bin) == set(X.columns)


def test_colonnes_binaires():
    # le "passthrough" du prétraitement suppose des colonnes 0/1 sans NaN
    _, cols_bin = load_raw()
    X, _ = clean()
    assert X[cols_bin].notna().all().all()
    assert X[cols_bin].isin([0, 1]).all().all()


# clean

def test_clean_sans_cible():
    X, _ = clean()
    assert "Case Type" not in X.columns
    assert "Unnamed: 0" not in X.columns


def test_clean_cible_binaire():
    X, y = clean()
    assert set(y.unique()) == {0, 1}
    assert len(X) == len(y)


# split_data

def test_split_disjoint():
    X, y = clean()
    X_train, X_test, _, _ = split_data(X, y)
    assert not set(X_train.index) & set(X_test.index)
    assert len(X_train) + len(X_test) == len(X)


def test_split_proportions():
    X, y = clean()
    _, X_test, _, _ = split_data(X, y)
    assert len(X_test) == pytest.approx(0.2 * len(X), abs=1)


def test_split_stratifie():
    X, y = clean()
    _, _, y_train, y_test = split_data(X, y)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)


def test_split_reproductible():
    X, y = clean()
    X_train_1, _, _, _ = split_data(X, y)
    X_train_2, _, _, _ = split_data(X, y)
    assert X_train_1.index.equals(X_train_2.index)
