from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nf1.config import AGE_COLUMNS, BINARY_COLUMNS

prepro = ColumnTransformer(
    [
        (
            "ages",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                ]
            ),
            AGE_COLUMNS,
        ),
        ("bin", "passthrough", BINARY_COLUMNS),
    ]
)
