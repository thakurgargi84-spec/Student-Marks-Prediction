import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = "best_model.pkl"

def train_models():

    df = pd.read_csv("student_marks.csv")

    X = df[['Study_Hours', 'Attendance', 'Previous_Marks', 'Assignments_Avg']]
    y = df['Final_Marks']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor()
    }

    scores = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        scores[name] = r2_score(y_test, preds)

    best_model_name = max(scores, key=scores.get)
    best_model = models[best_model_name]

    with open(MODEL_FILE, "wb") as f:
        pickle.dump((best_model, scores, best_model_name), f)

    return best_model, scores, best_model_name


def load_model():
    if not os.path.exists(MODEL_FILE):
        return train_models()

    with open(MODEL_FILE, "rb") as f:
        best_model, scores, best_model_name = pickle.load(f)

    return best_model, scores, best_model_name


model, scores, best_model_name = load_model()


def predict_marks(study, attendance, previous, assignment):
    input_data = [[study, attendance, previous, assignment]]
    prediction = model.predict(input_data)
    return round(prediction[0], 2)


def get_accuracy():
    return round(max(scores.values()), 3)


def get_scores():
    return scores


def get_best_model():
    return best_model_name


def get_grade(marks):
    if marks >= 90: return "A+"
    elif marks >= 80: return "A"
    elif marks >= 70: return "B"
    elif marks >= 60: return "C"
    elif marks >= 50: return "D"
    else: return "Fail"