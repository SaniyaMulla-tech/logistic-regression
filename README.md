# Student outlook

A Flask web app that estimates a student's dropout risk with a trained logistic regression model (`logistic.pkl`). The gauge updates as you move the sliders, and lists the factors with the biggest effect.

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask server and web page |
| `logistic.pkl` | Trained model (scikit-learn 1.6.1) |
| `requirements.txt` | Python dependencies |

## Run locally

Use Python 3.12.

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000.

## Deploy on Render

1. Push all the files, including `logistic.pkl`, to a GitHub repository.
2. In Render, create a **Web Service** from that repository.
3. Set the build command to `pip install -r requirements.txt`.
4. Set the start command to `gunicorn app:app`.
5. Add the environment variable `PYTHON_VERSION` = `3.12.8`.

## API

`POST /predict` takes JSON with all 14 features:

`first_generation`, `scholarship`, `high_school_gpa`, `admission_score`, `attendance_pct`, `study_hours_week`, `part_time_job_hours`, `lms_logins_week`, `stress_index`, `tuition_debt`, `sem1_gpa`, `sem1_credits_passed_pct`, `sem2_gpa`, `final_gpa`

It returns `risk` (0 to 1) and `effects` (the main factors).

## Assumptions to check

- Class `1` means "drops out". If not, change `RISK_CLASS` in `app.py` and the page wording.
- The model was trained on unscaled values. If you used a scaler, apply the same one before predicting.
- GPAs use a 0–4 scale, percentages 0–100, and yes/no fields 0 or 1. Adjust `GROUPS` in `app.py` if your data differs.

This estimate supports conversations with students. It should not be the only basis for any decision about them.
