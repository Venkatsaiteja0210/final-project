
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split 
from sklearn.metrics import mean_absolute_error

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "processed_data.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

print("Loading dataset and model...")

data = pd.read_csv(DATA_PATH)

X = data.drop(columns=["G1", "G2", "G3"])
y = data["G3"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = joblib.load(MODEL_PATH)

print("\nTesting one unseen student record...")

sample = X_test.iloc[[0]]
actual_score = y_test.iloc[0]

predicted_score = model.predict(sample)[0]

print("\nPREDICTION RESULTS")
print("-------------------------")
print(f"Predicted score: {predicted_score:.2f}")
print(f"Actual score: {actual_score:.2f}")
print(f"Absolute error: {abs(predicted_score - actual_score):.2f}")

print("\nPrediction test completed!")
