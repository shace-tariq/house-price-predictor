from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model/house_model.pkl")

@app.route("/", methods=["GET","POST"])
def home():
    if request.method == "POST":
        rm = float(request.form["rm"])
        lstat = float(request.form["lstat"])
        ptratio = float(request.form["ptratio"])

        prediction = model.predict([[rm, lstat, ptratio]])
        price = round(prediction[0],2)

        return render_template("index.html", result=price)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
