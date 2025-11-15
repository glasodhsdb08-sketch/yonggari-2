# app.py
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("risk_model.pkl")

RISK_KO = {"high": "높음", "mid": "중간", "low": "낮음"}
RISK_EMOJI = {"high": "🚨", "mid": "⚠️", "low": "🍃"}

@app.route("/", methods=["GET", "POST"])
def index():
    result_label = None
    result_raw = None
    probability = None

    if request.method == "POST":
        place_type = request.form.get("place_type")
        people_level = request.form.get("people_level")
        touch_level = request.form.get("touch_level")
        clean_level = request.form.get("clean_level")
        humidity_level = request.form.get("humidity_level")
        colonies = request.form.get("colonies")

        try:
            colonies_val = float(colonies)
        except (TypeError, ValueError):
            colonies_val = 0.0

        X_input = pd.DataFrame(
            [
                {
                    "place_type": place_type,
                    "people_level": people_level,
                    "touch_level": touch_level,
                    "clean_level": clean_level,
                    "humidity_level": humidity_level,
                    "colonies": colonies_val,
                }
            ]
        )

        pred = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0]
        classes = list(model.classes_)
        conf = float(proba[classes.index(pred)])

        result_raw = pred
        result_label = f"{RISK_EMOJI.get(pred,'')} 위험도 {RISK_KO.get(pred, pred)}"
        probability = f"{conf*100:.1f}%"

    return render_template(
        "index.html",
        result_label=result_label,
        result_raw=result_raw,
        probability=probability,
    )

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":
    app.run(debug=True)
