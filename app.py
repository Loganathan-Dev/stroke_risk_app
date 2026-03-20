from flask import Flask, render_template, request
import numpy as np
import pickle
import shap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

app = Flask(__name__)

# ==============================
# LOAD TRAINED MODEL
# ==============================
model = pickle.load(open("stroke_model.pkl", "rb"))

# Feature names in SAME order used during training
feature_names = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
    "sleep_time"
]

# ==============================
# LIME EXPLAINER
# ==============================
training_data = np.random.rand(100, 11)

lime_explainer = LimeTabularExplainer(
    training_data,
    feature_names=feature_names,
    class_names=["No Stroke", "Stroke"],
    mode="classification"
)

# ==============================
# SHAP EXPLAINER
# ==============================
shap_explainer = shap.TreeExplainer(model)


# ==============================
# HOME ROUTE
# ==============================
@app.route('/')
def home():
    return render_template("dashboard.html")


# ==============================
# PREDICTION ROUTE
# ==============================
@app.route('/predict', methods=['POST'])
def predict():

    # Read form inputs
    gender = int(request.form['gender'])
    age = float(request.form['age'])
    hypertension = int(request.form['hypertension'])
    heart_disease = int(request.form['heart_disease'])
    ever_married = int(request.form['ever_married'])
    work_type = int(request.form['work_type'])
    residence_type = int(request.form['residence_type'])
    avg_glucose_level = float(request.form['avg_glucose_level'])
    bmi = float(request.form['bmi'])
    smoking_status = int(request.form['smoking_status'])
    sleep_time = float(request.form['sleep_time'])

    # Arrange features in correct order
    values = [
        gender,
        age,
        hypertension,
        heart_disease,
        ever_married,
        work_type,
        residence_type,
        avg_glucose_level,
        bmi,
        smoking_status,
        sleep_time
    ]

    data = np.array(values).reshape(1, -1)

    # ==============================
    # MODEL PREDICTION
    # ==============================
    prob = model.predict_proba(data)[0][1]
    risk = "High Stroke Risk" if prob >= 0.5 else "Low Stroke Risk"


    # ==============================
    # SHAP EXPLANATION
    # ==============================
    shap_values = shap_explainer.shap_values(data)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    expected_value = shap_explainer.expected_value
    if isinstance(expected_value, list):
        expected_value = expected_value[0]

    plt.figure()

    shap.force_plot(
        expected_value,
        shap_values,
        data,
        matplotlib=True,
        show=False
    )

    plt.savefig("static/shap_plot.png", bbox_inches="tight")
    plt.close()


    # ==============================
    # LIME EXPLANATION
    # ==============================
    exp = lime_explainer.explain_instance(
        data[0],
        model.predict_proba,
        num_features=11
    )

    fig = exp.as_pyplot_figure()
    plt.savefig("static/lime_plot.png")
    plt.close()


    # ==============================
    # RENDER RESULT PAGE
    # ==============================
    return render_template(
        "result.html",
        risk=risk,
        probability=round(prob * 100, 2),
        shap_plot="static/shap_plot.png",
        lime_plot="static/lime_plot.png",
        age=age,
        gender=gender,
        hypertension=hypertension,
        heart_disease=heart_disease,
        avg_glucose_level=avg_glucose_level,
        bmi=bmi,
        ever_married=ever_married,
        work_type=work_type,
        residence_type=residence_type,
        smoking_status=smoking_status,
        sleep_time=sleep_time
    )


# ==============================
# RUN FLASK APP
# ==============================
if __name__ == "__main__":
    app.run(debug=True)