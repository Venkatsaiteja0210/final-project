# EduPredict AI

EduPredict AI is a student learning platform that estimates a student's final exam score and provides study recommendations based on their academic information.

## Features

- Estimates a final exam score using a machine learning model.
- Compares the estimated score with the student's target grade.
- Provides study recommendations based on study time and the score gap.

## How it works

The website collects six inputs: first period grade, second period grade, weekly study time, absences, previous class failures, and age. The frontend sends them to a Flask API. The API uses the trained model to estimate the final grade and returns a study plan.

## Project setup

- **Frontend:** HTML, CSS, and JavaScript, published with GitHub Pages.
- **Backend:** Python and Flask, hosted on Render.
- **Machine learning:** scikit-learn Random Forest model.
- **Model file:** `best_model.joblib`
- **Dataset:** `student-mat.csv`

## API

The prediction endpoint is:

```text
POST https://final-project-rvvc.onrender.com/api/predict
