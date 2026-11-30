
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset location
DATASET_PATH = BASE_DIR / "dataset" / "student-mat.csv"
 
def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}"
        )

    data = pd.read_csv(DATASET_PATH, sep=";")

    print("Dataset loaded successfully!")
    print("Dataset shape:", data.shape)

    return data


def preprocess_data(data):
    print("\nChecking missing values:")
    print(data.isnull().sum())

    # Remove duplicate rows
    data = data.drop_duplicates()

    print("\nPreprocessing completed!")
    print("Final dataset shape:", data.shape)

    return data


if __name__ == "__main__":
    data = load_dataset()
    processed_data = preprocess_data(data)

    # Save processed dataset
    output_path = BASE_DIR / "dataset" / "processed_data.csv"
    processed_data.to_csv(output_path, index=False)

    print("\nProcessed dataset saved successfully!")
    print("Location:", output_path)
