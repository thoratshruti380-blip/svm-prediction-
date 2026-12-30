import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "svc.pkl"), "rb") as f:
    model = pickle.load(f)

YES_NO = [(0, "No"), (1, "Yes")]

# name: (label, choices). Check these codes match the encoding used in training.
CHOICES = {
    "Gender": ("Gender", [(1, "Male"), (0, "Female")]),
    "Married": ("Married", YES_NO),
    "Dependents": ("Dependents", [(0, "0"), (1, "1"), (2, "2"), (3, "3 or more")]),
    "Education": ("Education", [(0, "Graduate"), (1, "Not graduate")]),
    "Self_Employed": ("Self-employed", YES_NO),
    "Credit_History": ("Credit history", [(1, "Meets guidelines"), (0, "Does not meet guidelines")]),
    "Property_Area": ("Property area", [(2, "Urban"), (1, "Semiurban"), (0, "Rural")]),
}

# name: (label, minimum, example)
NUMBERS = {
    "ApplicantIncome": ("Applicant income (monthly)", 0, 5000),
    "CoapplicantIncome": ("Co-applicant income (monthly)", 0, 1500),
    "LoanAmount": ("Loan amount (in thousands)", 1, 128),
    "Loan_Amount_Term": ("Loan term (months)", 1, 360),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan eligibility check</title>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
  :root { --green:#0f4c45; --mint:#e6f2ee; --gold:#f2b63d; --ink:#17302c; --red:#a63a32; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Figtree,sans-serif; background:var(--mint); color:var(--ink); }
  header { background:var(--green); color:#fff; padding:44px 20px 90px; }
  .wrap { max-width:760px; margin:auto; }
  h1 { font-family:Fraunces,serif; font-size:2.3rem; margin:0 0 8px; }
  main { padding:0 16px 40px; }
  form, .result { background:#fff; border-radius:14px; padding:28px; margin-top:-56px; border-top:6px solid var(--gold); }
  .result { margin:-56px auto 72px; border-top-color:var(--green); font-size:1.4rem; font-weight:600; }
  .result.no { border-top-color:var(--red); color:var(--red); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:18px; }
  label { display:block; font-weight:600; font-size:.92rem; }
  input, select { display:block; width:100%; margin-top:6px; padding:11px; font:inherit; font-weight:400;
                  border:1px solid #b7cdc7; border-radius:8px; background:#fff; color:var(--ink); }
  input:focus, select:focus, button:focus { outline:3px solid var(--gold); outline-offset:1px; }
  button { width:100%; margin-top:26px; padding:14px; font:inherit; font-weight:600; border:0;
           border-radius:8px; background:var(--gold); color:var(--ink); cursor:pointer; }
  small { display:block; margin-top:14px; text-align:center; }
</style>
</head>
<body>
<header><div class="wrap">
  <h1>Loan eligibility check</h1>
  <div>Enter the applicant’s details to see the model’s prediction.</div>
</div></header>
<main><div class="wrap">
  {% if message %}<div class="result {{ 'no' if not ok }}" role="status">{{ message }}</div>{% endif %}
  <form method="post">
    <div class="grid">
    {% for name, (label, options) in choices.items() %}
      <label>{{ label }}
        <select name="{{ name }}">
        {% for value, text in options %}
          <option value="{{ value }}" {{ 'selected' if values.get(name) == value|string }}>{{ text }}</option>
        {% endfor %}
        </select>
      </label>
    {% endfor %}
    {% for name, (label, low, example) in numbers.items() %}
      <label>{{ label }}
        <input type="number" step="any" min="{{ low }}" name="{{ name }}" value="{{ values.get(name, example) }}" required>
      </label>
    {% endfor %}
    </div>
    <button>Check eligibility</button>
    <small>This is a model prediction, not a lending decision.</small>
  </form>
</div></main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    message, ok = None, False
    if request.method == "POST":
        try:
            row = {name: float(request.form[name]) for name in model.feature_names_in_}
            ok = model.predict(pd.DataFrame([row]))[0] == "Y"
            message = "Predicted: loan approved" if ok else "Predicted: loan not approved"
        except (KeyError, ValueError):
            message = "Fill in every field with a valid number."
    return render_template_string(PAGE, message=message, ok=ok, values=request.form,
                                  choices=CHOICES, numbers=NUMBERS)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))