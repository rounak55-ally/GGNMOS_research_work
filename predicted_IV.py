"""
Predict full GGNMOS I-V curves with multiple models, then compare them
and pick the best one.

DIRECTION: Current -> Voltage (swapped)
  GGNMOS snapback curves have a region of negative differential resistance:
  right at the trigger point, voltage briefly DROPS while current jumps up.
  That makes Current a multi-valued function of Voltage near the trigger
  (bad for Voltage -> Current models). Current, on the other hand, behaves
  as the natural swept/independent variable for these curves (this also
  matches how ESD/TLP curve tracing is normally done - current-forced, so
  the trace can pass through the negative-resistance region without a
  discontinuous jump). So here we predict Voltage = f(Current, curve_id)
  instead of Current = f(Voltage, curve_id).

  Each point also gets a `curve_id` feature (which device/curve it came
  from), so the model learns Voltage = f(Current, curve_id). We hide a
  handful of ENTIRE curves from training (not just random points) and ask
  each model to reconstruct those unseen curves from scratch -> a realistic
  test of "can this model predict a full I-V curve".
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
N_TEST_CURVES = 15          # number of whole curves held out to test generalization
np.random.seed(RANDOM_STATE)

# --------------------------------------------------------------------------
# 1. Load and clean data
# --------------------------------------------------------------------------
df = pd.read_csv("All_data_ggnmos.csv", low_memory=False)
df = df.replace("-", np.nan).apply(pd.to_numeric, errors="coerce")

n_curves = df.shape[1] // 2
curve_names = [df.columns[2 * i].split("(")[1].split(")")[0] for i in range(n_curves)]

# --------------------------------------------------------------------------
# 2. Reshape into long format: voltage, current, curve_id
# --------------------------------------------------------------------------
rows = []
for cid in range(n_curves):
    x = df.iloc[:, 2 * cid]
    y = df.iloc[:, 2 * cid + 1]
    mask = x.notna() & y.notna()
    for v, i in zip(x[mask].values, y[mask].values):
        rows.append((v, cid, i))

long_df = pd.DataFrame(rows, columns=["voltage", "curve_id", "current"])
print("Total points:", len(long_df), "| Total curves:", n_curves)

# --------------------------------------------------------------------------
# 3. Split by WHOLE CURVES (not random points) -> real generalization test
# --------------------------------------------------------------------------
all_ids = np.arange(n_curves)
train_ids, test_ids = train_test_split(
    all_ids, test_size=N_TEST_CURVES, random_state=RANDOM_STATE
)

train_df = long_df[long_df.curve_id.isin(train_ids)]
test_df = long_df[long_df.curve_id.isin(test_ids)]

# ---- SWAPPED: input = current, curve_id | target = voltage ----
X_train = train_df[["current", "curve_id"]].values
y_train = train_df["voltage"].values
X_test = test_df[["current", "curve_id"]].values
y_test = test_df["voltage"].values

print(f"Train points: {len(X_train)} from {len(train_ids)} curves")
print(f"Test points : {len(X_test)} from {len(test_ids)} curves (never seen in training)")

# --------------------------------------------------------------------------
# 4. Models to compare
# --------------------------------------------------------------------------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "Decision Tree": (DecisionTreeRegressor(max_depth=25, random_state=RANDOM_STATE), X_train, X_test),
    "Random Forest": (RandomForestRegressor(n_estimators=100, max_depth=20,
                                             random_state=RANDOM_STATE, n_jobs=2), X_train, X_test),
    "Gradient Boosting": (GradientBoostingRegressor(n_estimators=100, max_depth=4,
                                                     random_state=RANDOM_STATE), X_train, X_test),
    "K-Nearest Neighbors": (KNeighborsRegressor(n_neighbors=5), X_train_s, X_test_s),
    "MLP Neural Net": (MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500,
                                     random_state=RANDOM_STATE), X_train_s, X_test_s),
}

results = {}
predictions = {}

for name, (model, xtr, xte) in models.items():
    model.fit(xtr, y_train)
    pred = model.predict(xte)
    predictions[name] = pred
    results[name] = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
        "model": model,
    }

# --------------------------------------------------------------------------
# 5. Compare models
# --------------------------------------------------------------------------
summary = pd.DataFrame({k: {m: v for m, v in r.items() if m != "model"} for k, r in results.items()}).T
summary = summary.sort_values("R2", ascending=False)
print("\nModel comparison on held-out (unseen) curves:")
print(summary.to_string(float_format=lambda x: f"{x:.6f}"))

best_model_name = summary.index[0]
print(f"\nBest model: {best_model_name}  (R2 = {summary.loc[best_model_name, 'R2']:.4f})")

# --------------------------------------------------------------------------
# 6. Plot predicted vs actual FULL CURVE for a couple unseen test curves
#    (still plotted with Voltage on Y axis vs Current on X axis, matching
#     the classic I-V curve look, even though Current is now the model input)
# --------------------------------------------------------------------------
sample_curve_ids = test_ids[:3]

fig, axes = plt.subplots(1, len(sample_curve_ids), figsize=(6 * len(sample_curve_ids), 5))
if len(sample_curve_ids) == 1:
    axes = [axes]

best_model = results[best_model_name]["model"]
best_scaler_used = best_model_name in ("K-Nearest Neighbors", "MLP Neural Net")

for ax, cid in zip(axes, sample_curve_ids):
    curve = long_df[long_df.curve_id == cid].sort_values("current")
    Xc = curve[["current", "curve_id"]].values
    Xc_in = scaler.transform(Xc) if best_scaler_used else Xc
    pred_curve = best_model.predict(Xc_in)

    ax.plot(curve.current, curve.voltage, "o-", label="Actual", markersize=3)
    ax.plot(curve.current, pred_curve, "--", label="Predicted", linewidth=2)
    ax.set_title(f"Curve: {curve_names[cid]}")
    ax.set_xlabel("Current (A)")
    ax.set_ylabel("Voltage (V)")
    ax.legend()
    ax.grid(alpha=0.3)

plt.suptitle(f"Best model: {best_model_name} — Predicted vs Actual on unseen curves "
             "(Current -> Voltage)", fontsize=14)
plt.tight_layout()
plt.savefig("best_model_curves_swapped.png", dpi=150)
print("\nSaved plot: best_model_curves_swapped.png")

# --------------------------------------------------------------------------
# 7. Bar chart comparing model errors
# --------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
summary["RMSE"].plot(kind="bar", color="steelblue")
plt.ylabel("RMSE (lower is better)")
plt.title("Model comparison on unseen curves (Current -> Voltage)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("model_comparison_swapped.png", dpi=150)
print("Saved plot: model_comparison_swapped.png")