
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor 
from sklearn.inspection import permutation_importance

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "processed_data.csv"
OUTPUT_PATH = BASE_DIR / "models" / "feature_importance.csv"

print("Loading dataset...")

data = pd.read_csv(DATA_PATH)

# Features and target
X = data.drop(columns=["G1", "G2", "G3"])
y = data["G3"]

# Identify columns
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

# Model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training model...")

model.fit(X_train, y_train)

# Calculate permutation importance
print("Calculating feature importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=10,
    random_state=42
)

# Create results table
results = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean,
    "Std_Deviation": importance.importances_std
})

results = results.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE RESULTS")
print("=" * 45)

print(results.to_string(index=False))

# Save results
OUTPUT_PATH.parent.mkdir(exist_ok=True)

results.to_csv(OUTPUT_PATH, index=False)

print("\nFeature analysis completed!")
print("Results saved at:", OUTPUT_PATH)
