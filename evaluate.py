
import pandas as pd

from pathlib import Path
from sklearn.model_selection import cross_validate, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer 
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor

# Project path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "processed_data.csv"

# Load dataset
print("Loading dataset...")

data = pd.read_csv(DATA_PATH)

X = data.drop(columns=["G1", "G2", "G3"])
y = data["G3"]

# Identify features
numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numerical_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    ),

    "Baseline": DummyRegressor(strategy="mean")
}

# Five-fold cross validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nStarting 5-Fold Cross Validation...")

for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "r2": "r2"
        }
    )

    mae = -scores["test_mae"].mean()
    r2 = scores["test_r2"].mean()

    print("\n" + "=" * 35)
    print(name)
    print("=" * 35)

    print("Average MAE:", round(mae, 2))
    print("Average R2:", round(r2, 2))

print("\nMODEL VALIDATION COMPLETED!")
