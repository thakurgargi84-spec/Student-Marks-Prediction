from flask import Flask, render_template, request
from model import predict_marks, get_accuracy, get_grade, get_scores, get_best_model

app = Flask(__name__)

@app.route('/')
def home():
    accuracy = get_accuracy()
    scores = get_scores()
    best_model = get_best_model()

    return render_template(
        "index.html",
        accuracy=accuracy,
        scores=scores,
        best_model=best_model
    )

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/predict', methods=['POST'])
def predict():

    study = float(request.form['study'])
    attendance = float(request.form['attendance'])
    previous = float(request.form['previous'])
    assignment = float(request.form['assignment'])

    predicted_marks = predict_marks(study, attendance, previous, assignment)
    grade = get_grade(predicted_marks)
    accuracy = get_accuracy()

    scores = get_scores()
    best_model = get_best_model()

    labels = ['Study Hours', 'Attendance', 'Previous Marks', 'Assignments']
    values = [study, attendance, previous, assignment]

    return render_template(
        "results.html",
        predicted_marks=predicted_marks,
        grade=grade,
        accuracy=accuracy,
        labels=labels,
        values=values,
        scores=scores,
        best_model=best_model
    )

if __name__ == "__main__":
    app.run(debug=True)