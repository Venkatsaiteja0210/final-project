
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "processed_data.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# 1. Load dataset
print("Loading processed dataset...")

data = pd.read_csv(DATA_PATH)

print("Dataset loaded:", data.shape)

# 2. Select target and features
# G3 = Final examination grade
# G1 and G2 are excluded to avoid using earlier exam grades

X = data.drop(columns=["G1", "G2", "G3"])
y = data["G3"]

# 3. Identify numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# 4. Preprocessing pipeline
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Define machine learning models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=10
    )
}

results = {}
trained_models = {}

# 7. Train and evaluate models
for name, algorithm in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    trained_models[name] = pipeline

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 2))

# 8. Compare models using MAE
best_model_name = min(
    results,
    key=lambda name: results[name]["MAE"]
)

best_model = trained_models[best_model_name]

# 9. Save best model
model_path = MODEL_DIR / "best_model.joblib"

joblib.dump(best_model, model_path)

print("\n" + "=" * 40)
print("MODEL TRAINING COMPLETED!")
print("=" * 40)

print("Best Model:", best_model_name)
print("Best MAE:", round(results[best_model_name]["MAE"], 2))
print("Best RMSE:", round(results[best_model_name]["RMSE"], 2))
print("Best R2:", round(results[best_model_name]["R2"], 2))

print("\nModel saved successfully!")
print("Location:", model_path)
