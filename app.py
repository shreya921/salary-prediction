from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the model once
model = joblib.load("myfirst_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        x = float(request.form["experience"])

        features = np.array([[x]])

        prediction = model.predict(features)[0]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)