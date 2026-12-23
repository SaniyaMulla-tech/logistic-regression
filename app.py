"""Student outlook: a Flask front end for logistic.pkl (logistic regression)."""
import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).with_name("logistic.pkl"), "rb") as f:
    model = pickle.load(f)

# Assumption: class 1 means "student at risk of dropping out".
RISK_CLASS = 1

# name: (label, min, max, step, default). Edit the ranges to match your training data.
GROUPS = {
    "Background": {
        "first_generation": ("First-generation student", 0, 1, 1, 0),
        "scholarship": ("Has a scholarship", 0, 1, 1, 0),
        "tuition_debt": ("Has tuition debt", 0, 1, 1, 0),
    },
    "Academics": {
        "high_school_gpa": ("High school GPA", 0, 4, 0.1, 3.0),
        "admission_score": ("Admission score", 0, 100, 1, 70),
        "sem1_gpa": ("Semester 1 GPA", 0, 4, 0.1, 2.8),
        "sem1_credits_passed_pct": ("Semester 1 credits passed (%)", 0, 100, 1, 80),
        "sem2_gpa": ("Semester 2 GPA", 0, 4, 0.1, 2.8),
        "final_gpa": ("Final GPA", 0, 4, 0.1, 2.8),
    },
    "Habits and wellbeing": {
        "attendance_pct": ("Attendance (%)", 0, 100, 1, 80),
        "study_hours_week": ("Study hours per week", 0, 60, 1, 15),
        "part_time_job_hours": ("Part-time job hours per week", 0, 40, 1, 10),
        "lms_logins_week": ("Learning portal logins per week", 0, 40, 1, 8),
        "stress_index": ("Stress index", 1, 10, 1, 5),
    },
}
FIELDS = {k: v for group in GROUPS.values() for k, v in group.items()}
FEATURES = list(model.feature_names_in_)  # the column order used in training


@app.get("/")
def home():
    return render_template_string(PAGE, groups=GROUPS)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    row = {}
    for name in FEATURES:
        label, low, high = FIELDS[name][:3]
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"Enter a number for {label}."), 400
        if not math.isfinite(value) or not low <= value <= high:
            return jsonify(error=f"{label} must be between {low} and {high}."), 400
        row[name] = value

    X = pd.DataFrame([row], columns=FEATURES)
    index = list(model.classes_).index(RISK_CLASS)
    risk = float(model.predict_proba(X)[0][index])

    # Each feature's push on the log-odds, compared with the default profile.
    effects = [
        (FIELDS[n][0], float(c) * (row[n] - FIELDS[n][4]))
        for n, c in zip(FEATURES, model.coef_[0])
    ]
    effects = sorted((e for e in effects if abs(e[1]) > 0.01), key=lambda e: -abs(e[1]))
    return jsonify(risk=risk, effects=effects[:4])


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student outlook</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&family=Atkinson+Hyperlegible:wght@400;700&display=swap" rel="stylesheet">
<style>
:root{--ink:#14213d;--paper:#eef2f8;--card:#fff;--sun:#ffb000;--safe:#0f9d8a;--watch:#d98200;--risk:#d7385e;--line:#d5ddea}
*{box-sizing:border-box;margin:0}
body{background:var(--paper);color:var(--ink);font:16px/1.5 "Atkinson Hyperlegible",system-ui,sans-serif}
header{background:var(--ink);color:#fff;padding:48px 24px 130px}
.wrap{max-width:1120px;margin:auto}
h1{font:800 clamp(2.4rem,6vw,4.5rem)/1 "Bricolage Grotesque",sans-serif;letter-spacing:-.02em}
header p{max-width:52ch;margin-top:14px;color:#c9d4ea}
main{display:grid;grid-template-columns:1fr 360px;gap:24px;margin:-90px auto 40px;padding:0 24px;max-width:1168px;align-items:start}
form,aside{background:var(--card);border-radius:20px;box-shadow:0 20px 50px -25px #14213d55}
form{padding:28px}
fieldset{border:0;padding:0;margin-bottom:28px;display:grid;grid-template-columns:repeat(2,1fr);gap:18px 32px}
legend{font:800 1.35rem "Bricolage Grotesque",sans-serif;margin-bottom:14px}
label{display:flex;justify-content:space-between;gap:8px}
output{font-weight:700}
input[type=range],select{width:100%;margin-top:6px;accent-color:var(--ink)}
select{padding:8px;border:1px solid var(--line);border-radius:8px;font:inherit;background:#fff;color:var(--ink)}
button{font:700 1rem "Atkinson Hyperlegible",sans-serif;border:2px solid var(--ink);border-radius:999px;padding:10px 20px;cursor:pointer;background:#fff;color:var(--ink)}
button:hover{background:var(--sun)}
:focus-visible{outline:3px solid var(--sun);outline-offset:3px}
.presets{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:28px}
aside{position:sticky;top:16px;padding:28px;text-align:center;--tone:var(--safe)}
svg{width:100%}
path{fill:none;stroke-width:22;stroke-linecap:round}
#arc{stroke:var(--tone);stroke-dasharray:100;stroke-dashoffset:100;transition:stroke-dashoffset .6s,stroke .3s}
#pct{font:800 4rem/1 "Bricolage Grotesque",sans-serif;margin-top:-52px}
#verdict{font-weight:700;color:var(--tone);font-size:1.2rem;margin:12px 0 22px}
ul{list-style:none;padding:0;text-align:left}
li{display:flex;justify-content:space-between;gap:12px;padding:9px 0;border-top:1px solid var(--line)}
.up{color:var(--risk)}.down{color:var(--safe)}
small{display:block;margin-top:18px;color:#5b6784}
@media(max-width:860px){main{grid-template-columns:1fr}aside{position:static;order:-1}}
@media(max-width:560px){fieldset{grid-template-columns:1fr}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<header><div class="wrap">
  <h1>Student outlook</h1>
  <p>Move the sliders to describe a student. The dropout risk updates as you go.</p>
</div></header>
<main>
  <form id="form" onsubmit="return false">
    <div class="presets">
      <button type="button" data-preset="thriving">Try a thriving student</button>
      <button type="button" data-preset="struggling">Try a struggling student</button>
      <button type="reset">Reset</button>
    </div>
    {% for title, fields in groups.items() %}
    <fieldset><legend>{{ title }}</legend>
      {% for name, (label, low, high, step, default) in fields.items() %}
      <div>
        <label for="{{ name }}">{{ label }}{% if high != 1 %}<output id="{{ name }}-out">{{ default }}</output>{% endif %}</label>
        {% if high == 1 %}
        <select id="{{ name }}" name="{{ name }}"><option value="0" selected>No</option><option value="1">Yes</option></select>
        {% else %}
        <input type="range" id="{{ name }}" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}" value="{{ default }}">
        {% endif %}
      </div>
      {% endfor %}
    </fieldset>
    {% endfor %}
  </form>
  <aside id="panel" aria-live="polite">
    <svg viewBox="0 0 220 125" aria-hidden="true">
      <path d="M20 110A90 90 0 0 1 200 110" stroke="#e4e9f2"/>
      <path id="arc" pathLength="100" d="M20 110A90 90 0 0 1 200 110"/>
    </svg>
    <div id="pct">–</div>
    <p id="verdict">Calculating</p>
    <ul id="effects"></ul>
    <small>Factors are compared with the starting profile. This is a model estimate, not a decision about any student.</small>
  </aside>
</main>
<script>
const form = document.getElementById("form"), $ = id => document.getElementById(id);
const presets = {
  thriving: {first_generation:0,scholarship:1,tuition_debt:0,high_school_gpa:3.7,admission_score:88,sem1_gpa:3.6,sem1_credits_passed_pct:98,sem2_gpa:3.6,final_gpa:3.7,attendance_pct:94,study_hours_week:25,part_time_job_hours:5,lms_logins_week:15,stress_index:3},
  struggling: {first_generation:1,scholarship:0,tuition_debt:1,high_school_gpa:2.6,admission_score:55,sem1_gpa:2.0,sem1_credits_passed_pct:55,sem2_gpa:1.7,final_gpa:1.8,attendance_pct:55,study_hours_week:6,part_time_job_hours:28,lms_logins_week:2,stress_index:8}
};
let timer, latest = 0;
function refresh(){
  form.querySelectorAll("input[type=range]").forEach(i => $(i.id + "-out").textContent = i.value);
  clearTimeout(timer);
  timer = setTimeout(predict, 150);
}
async function predict(){
  const id = ++latest;
  try {
    const res = await fetch("/predict", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify(Object.fromEntries(new FormData(form)))});
    const data = await res.json();
    if (id !== latest) return;
    if (!res.ok) throw new Error(data.error);
    const r = data.risk;
    const [tone, text] = r < .35 ? ["safe","Low risk"] : r < .65 ? ["watch","Worth a check-in"] : ["risk","High risk"];
    $("panel").style.setProperty("--tone", `var(--${tone})`);
    $("arc").style.strokeDashoffset = 100 - r * 100;
    $("pct").textContent = (r * 100).toFixed(1) + "%";
    $("verdict").textContent = text;
    $("effects").replaceChildren(...data.effects.map(([label, v]) => {
      const li = document.createElement("li"), a = document.createElement("span"), b = document.createElement("span");
      a.textContent = label;
      b.textContent = v > 0 ? "raises risk" : "lowers risk";
      b.className = v > 0 ? "up" : "down";
      li.append(a, b);
      return li;
    }));
  } catch (err) {
    if (id === latest) $("verdict").textContent = err.message || "Could not reach the server. Try again.";
  }
}
form.addEventListener("input", refresh);
form.addEventListener("reset", () => setTimeout(refresh));
document.querySelectorAll("[data-preset]").forEach(b => b.onclick = () => {
  for (const [k, v] of Object.entries(presets[b.dataset.preset])) form.elements[k].value = v;
  refresh();
});
refresh();
</script>
</body>
</html>"""


if __name__ == "__main__":
    app.run(debug=False)
