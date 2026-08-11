# Equipment Predictive Maintenance (Remaining Useful Life Prediction)

Predicts how many operating cycles remain before a piece of equipment fails,
based on sensor readings — a core data science use case in oil & gas,
manufacturing, and heavy industry (avoiding unplanned downtime is a major
cost driver in these sectors).

## What this project does
- Simulates degradation trajectories for a fleet of 100 machines, each with
  sensors (temperature, vibration, pressure, rotational speed, oil quality)
  that drift as the unit approaches failure
- Splits data **by unit** (not by row) to avoid leaking a machine's own
  future into its own training data — a common mistake in time-series /
  sensor problems
- Trains and compares: **Linear Regression, Random Forest, Gradient
  Boosting** to predict Remaining Useful Life (RUL)
- Evaluates with MAE, RMSE, and R²
- Visualizes predicted vs. actual RUL, a sample degradation trajectory, and
  feature importance

## Using a real dataset instead
Swap `generate_synthetic_data()` for the **NASA CMAPSS Turbofan Engine
Degradation dataset** (the industry-standard benchmark for this problem):
https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

It's space-separated with columns: `unit_id, cycle, 3 operational settings,
21 sensor readings`. Load with:
```python
pd.read_csv(path, sep=r"\s+", header=None)
```
then rename columns to match this script, or adapt the feature list.

## Setup
```bash
pip install -r requirements.txt
python predictive_maintenance.py
```

## Results
See `results/` for:
- `model_comparison.csv`
- `predicted_vs_actual.png`
- `sample_degradation_trajectory.png`
- `feature_importance.png`

## Tech stack
Python, pandas, scikit-learn, matplotlib
