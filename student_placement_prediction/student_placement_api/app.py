from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("student_placement_model.pkl")
scaler = joblib.load("scaler.pkl")


def prepare_features(data):
    age = float(data["Age"])
    gender = data["Gender"]
    stream = data["Stream"]
    internships = float(data["Internships"])
    cgpa = float(data["CGPA"])
    hostel = float(data["Hostel"])
    backlogs = float(data["HistoryOfBacklogs"])

    # Gender One-Hot Encoding
    male = 1 if gender == "Male" else 0
    female = 1 if gender == "Female" else 0

    # Stream One-Hot Encoding
    ec = 0
    cs = 0
    it = 0
    mech = 0
    electrical = 0
    civil = 0

    if stream == "Electronics And Communication":
        ec = 1
    elif stream == "Computer Science":
        cs = 1
    elif stream == "Information Technology":
        it = 1
    elif stream == "Mechanical":
        mech = 1
    elif stream == "Electrical":
        electrical = 1
    elif stream == "Civil":
        civil = 1

    features = np.array([[
        age,
        male,
        female,
        ec,
        cs,
        it,
        mech,
        electrical,
        civil,
        internships,
        cgpa,
        hostel,
        backlogs
    ]])

    return scaler.transform(features)


# ---------------- WEBSITE ---------------- #

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = prepare_features(request.form)

        prediction = model.predict(features)[0]

        if prediction == 1:
            result = "Placed"
            color = "green"
        else:
            result = "Not Placed"
            color = "red"

        return render_template(
            "result.html",
            prediction=result,
            color=color
        )

    except Exception as e:
        return str(e)


# ---------------- API ---------------- #

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()

        features = prepare_features(data)

        prediction = model.predict(features)[0]

        return jsonify({
            "prediction": int(prediction),
            "result": "Placed" if prediction == 1 else "Not Placed"
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)
