r"""
Equipment Predictive Maintenance - Remaining Useful Life (RUL) Prediction
--------------------------------------------------------------------------
Predicts how many operating cycles remain before a piece of equipment
(e.g. a pump, compressor, or turbine) fails, based on sensor readings.
This is one of the most common real-world data science applications in
oil & gas, manufacturing, and heavy industry.

Swap in the real NASA CMAPSS Turbofan Engine Degradation dataset:
https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
(search "Turbofan Engine Degradation Simulation Data Set")
The file format is space-separated columns: unit_id, cycle, 3 operational
settings, then 21 sensor readings. Load with:
    pd.read_csv(path, sep=r"\s+", header=None)
and rename columns to match what this script expects.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def generate_synthetic_data(n_units=100, max_cycles=300):
    """Simulates degradation trajectories for a fleet of machines.
    Each unit runs until failure; sensors drift as the unit degrades."""
    rows = []
    for unit_id in range(1, n_units + 1):
        life = np.random.randint(120, max_cycles)
        degradation_rate = np.random.uniform(0.8, 1.2)
        base_temp = np.random.uniform(60, 70)
        base_vibration = np.random.uniform(0.5, 1.0)
        base_pressure = np.random.uniform(90, 110)

        for cycle in range(1, life + 1):
            wear = (cycle / life) * degradation_rate
            temperature = base_temp + wear * 25 + np.random.normal(0, 1.5)
            vibration = base_vibration + wear * 4 + np.random.normal(0, 0.2)
            pressure = base_pressure - wear * 15 + np.random.normal(0, 2)
            rotational_speed = 1500 - wear * 200 + np.random.normal(0, 20)
            oil_quality_index = 100 - wear * 60 + np.random.normal(0, 3)

            rul = life - cycle  # remaining useful life (target)

            rows.append({
                "unit_id": unit_id,
                "cycle": cycle,
                "temperature": temperature,
                "vibration": vibration,
                "pressure": pressure,
                "rotational_speed": rotational_speed,
                "oil_quality_index": oil_quality_index,
                "RUL": rul,
            })
    return pd.DataFrame(rows)


def main():
    print("Generating synthetic sensor degradation data...")
    df = generate_synthetic_data()
    print(f"Dataset shape: {df.shape} | Units: {df['unit_id'].nunique()}")

    feature_cols = ["cycle", "temperature", "vibration", "pressure",
                     "rotational_speed", "oil_quality_index"]
    X = df[feature_cols]
    y = df["RUL"]

    # split by unit so we don't leak a machine's own trajectory across train/test
    unit_ids = df["unit_id"].unique()
    train_units, test_units = train_test_split(unit_ids, test_size=0.2, random_state=RANDOM_STATE)
    train_mask = df["unit_id"].isin(train_units)
    test_mask = df["unit_id"].isin(test_units)

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    results = []
    predictions = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        predictions[name] = preds
        results.append({
            "model": name,
            "MAE": mean_absolute_error(y_test, preds),
            "RMSE": mean_squared_error(y_test, preds) ** 0.5,
            "R2": r2_score(y_test, preds),
        })

    results_df = pd.DataFrame(results).sort_values("MAE")
    print("\n=== Model Comparison ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("results/model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["model"]
    best_preds = predictions[best_name]

    # Predicted vs actual RUL
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_preds, alpha=0.3, s=10)
    lims = [0, max(y_test.max(), best_preds.max())]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel("Actual RUL (cycles)")
    plt.ylabel("Predicted RUL (cycles)")
    plt.title(f"Predicted vs Actual RUL - {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/predicted_vs_actual.png", dpi=150)
    plt.close()

    # Example degradation trajectory for one unit
    sample_unit = df[df["unit_id"] == test_units[0]]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.flat, ["temperature", "vibration", "pressure", "oil_quality_index"]):
        ax.plot(sample_unit["cycle"], sample_unit[col])
        ax.set_title(col)
        ax.set_xlabel("cycle")
    plt.suptitle(f"Sensor Degradation Over Time - Unit {test_units[0]}")
    plt.tight_layout()
    plt.savefig("results/sample_degradation_trajectory.png", dpi=150)
    plt.close()

    # Feature importance for best tree-based model
    if best_name in ("Random Forest", "Gradient Boosting"):
        model = models[best_name]
        importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
        plt.figure(figsize=(7, 5))
        importances.plot(kind="barh")
        plt.title(f"Feature Importance - {best_name}")
        plt.tight_layout()
        plt.savefig("results/feature_importance.png", dpi=150)
        plt.close()

    print(f"\nBest model: {best_name}")
    print("Plots and results saved to results/")


if __name__ == "__main__":
    main()
