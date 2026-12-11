from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from nf1.data import load_raw


cols_age, cols_bin = load_raw()

prepro = ColumnTransformer([
    ("ages", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]), cols_age),
    ("bin", "passthrough", cols_bin),
])
