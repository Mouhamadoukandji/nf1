import pandas as pd
from sklearn.model_selection import train_test_split

from nf1.config import AGE_COLUMNS, DATA_RAW, SEED, TEST_SIZE

df = pd.read_excel(DATA_RAW)

cols_bin = [
    col for col in df.columns
    if col not in AGE_COLUMNS + ["Case Type", "Unnamed: 0"]
]

# Case Type est déjà codée 0/1; on garde ces valeurs sans supposer leur signification.
y = df["Case Type"].astype("int64")
X = df.drop(columns=["Case Type", "Unnamed: 0"])


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
)