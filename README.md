# Retention Radar

An AI-assisted customer retention engine prototype built for exploring how customer signals can be converted into prioritized interventions.

## What it does
- Generates a synthetic customer dataset
- Predicts churn risk with a Random Forest classifier
- Prioritizes accounts by risk
- Explains the strongest risk signals
- Analyzes customer messages for sentiment, cancellation intent, urgency, and friction themes
- Recommends a human follow-up action
- Generates an editable recovery message
- Tracks intervention outcomes

## Product idea

**Signal → Risk → Explanation → Action → Outcome**

The design intentionally keeps a human in the loop: AI handles volume and prioritization while people handle judgment and escalations.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tech
Python, Pandas, NumPy, Scikit-learn, Streamlit

## Note
This is a portfolio prototype using synthetic data. It is not intended for production customer decisions without validation, privacy controls, monitoring, and human review.
