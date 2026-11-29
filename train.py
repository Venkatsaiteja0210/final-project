from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student-mat.csv"
MODEL_PATH = BASE_DIR / "best_model.joblib"

FEATURES = [
    "G1",
    "G2",
    "studytime",
    "absences",
    "failures",
    "age",
]

data = pd.read_csv(DATA_PATH, sep=";")

X = data[FEATURES]
y = data["G3"]

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=10,
)

model.fit(X, y)
joblib.dump(model, MODEL_PATH)

print(f"Model trained and saved to: {MODEL_PATH}")
