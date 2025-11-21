from part2_house_value_regression import perform_hyperparameter_search, save_regressor
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime


# Load data
data = pd.read_csv("housing.csv")
x = data.loc[:, data.columns != "median_house_value"]
y = data.loc[:, ["median_house_value"]]

# Split into 80% (for search/training) and 20% (held-out test)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Run hyperparameter search on the 80% training set
'''best_params, best_model, train_curve, val_curve = perform_hyperparameter_search(
    x_train, y_train,
    val_fraction=0.2,
    verbose=True
)'''

# Used to get around re-running grid-search for visualisations
from part2_house_value_regression import Regressor, save_regressor

best_model = Regressor(
    x,
    nb_epoch=500,
    hidden_layers=[256, 128, 128, 64],
    lr=0.01,
    batch_size=64,
    dropout=0.0,
    l2_reg=0.0,
)

x_subtrain, x_val, y_subtrain, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42
)

best_model.fit(x_subtrain, y_subtrain, verbose=True, validation_data=(x_val, y_val))
save_regressor(best_model)

train_curve = best_model.training_losses
val_curve = best_model.validation_losses 

baseline_info = getattr(best_model, "validation_baseline", None)


# print("Best hyperparameters:", best_params)

# Evaluate the best model on the training set (the 80% used for search/training)
y_pred_train = best_model.predict(x_train)
mse_train = mean_squared_error(y_train, y_pred_train)
rmse_train = np.sqrt(mse_train)
r2_train = r2_score(y_train, y_pred_train)
print(f"Train R^2: {r2_train:.4f}")
print(f"Train MSE: {mse_train:.4f}")
print(f"Train RMSE: {rmse_train:.4f}")

# Evaluate the best model on the held-out 20% test set
y_pred_test = best_model.predict(x_test)
mse_test = mean_squared_error(y_test, y_pred_test)
rmse_test = np.sqrt(mse_test)
r2 = r2_score(y_test, y_pred_test)
print(f"Test R^2: {r2:.4f}")
print(f"Test MSE: {mse_test:.4f}")
print(f"Test RMSE: {rmse_test:.4f}")
if baseline_info:
    print(f"Validation baseline RMSE (median): {baseline_info['validation_baseline_rmse']:.4f}")
    print(f"Validation median (baseline): {baseline_info['validation_median']:.4f}")
test_values = y_test.values.flatten()
test_median = float(np.median(test_values))
baseline_test_preds = np.full_like(test_values, test_median)
baseline_test_rmse = np.sqrt(mean_squared_error(test_values, baseline_test_preds))
print(f"Test median (baseline): {test_median:.4f}")
print(f"Test baseline RMSE (median): {baseline_test_rmse:.4f}")


# Save the best model to part2_model.pickle
#save_regressor(best_model)

run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
baseline_metrics_path = f"baseline_metrics_{run_timestamp}.txt"
validation_median = baseline_info["validation_median"] if baseline_info else float("nan")
validation_rmse = baseline_info["validation_baseline_rmse"] if baseline_info else float("nan")
with open(baseline_metrics_path, "w") as metrics_file:
    metrics_file.write("Validation baseline (median)\n")
    metrics_file.write(f"  Median value: {validation_median:.6f}\n")
    metrics_file.write(f"  RMSE: {validation_rmse:.6f}\n\n")
    metrics_file.write("Test baseline (median)\n")
    metrics_file.write(f"  Median value: {test_median:.6f}\n")
    metrics_file.write(f"  RMSE: {baseline_test_rmse:.6f}\n")
print(f"Saved baseline metrics to {baseline_metrics_path}")

# Display Loss Plot
loss_plot_path = f"loss_curves_{run_timestamp}.png"
plt.figure(figsize=(8, 6))
plt.plot(train_curve, label="Training loss")
plt.plot(val_curve, label="Validation loss")
plt.title("Best model training/validation curves")
plt.legend()
plt.tight_layout()
plt.savefig(loss_plot_path, dpi=150)
plt.close()
print(f"Saved loss curves plot to {loss_plot_path}")

y_true = y_test.values.flatten()
y_pred = y_pred_test.flatten()
residuals = y_pred - y_true

# Predicted vs Actual Scatter Plot
pred_plot_path = f"pred_vs_actual_{run_timestamp}.png"
plt.figure(figsize=(8, 8))
plt.scatter(
    y_true,
    y_pred,
    alpha=0.6,
    edgecolor="k",
    linewidth=0.2,
    label="Predictions",
)
axis_min = min(y_true.min(), y_pred.min())
axis_max = max(y_true.max(), y_pred.max())
plt.plot(
    [axis_min, axis_max],
    [axis_min, axis_max],
    "r--",
    linewidth=1,
    label="Ideal fit (45°)",
)
plt.xlabel("Actual median house value")
plt.ylabel("Predicted median house value")
plt.title("Predicted vs Actual Home Values")
plt.legend()
plt.annotate(
    f"RMSE: {rmse_test:,.2f}",
    xy=(0.05, 0.95),
    xycoords="axes fraction",
    ha="left",
    va="top",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
)
plt.tight_layout()
plt.savefig(pred_plot_path, dpi=150)
plt.close()
print(f"Saved predicted-vs-actual plot to {pred_plot_path}")

# Residual Plot (Errors vs Actual Prices)
residual_plot_path = f"residuals_{run_timestamp}.png"
plt.figure(figsize=(8, 6))
plt.scatter(
    y_true,
    residuals,
    alpha=0.6,
    edgecolor="k",
    linewidth=0.2,
)
plt.axhline(0, color="r", linestyle="--", linewidth=1)
plt.xlabel("Actual median house value")
plt.ylabel("Residual (prediction - actual)")
plt.title("Residuals vs Actual Prices")
plt.tight_layout()
plt.savefig(residual_plot_path, dpi=150)
plt.close()
print(f"Saved residual plot to {residual_plot_path}")

# Histogram of Prediction Errors
residual_hist_path = f"residual_hist_{run_timestamp}.png"
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, alpha=0.7, color="steelblue", edgecolor="black")
plt.axvline(0, color="r", linestyle="--", linewidth=1)
plt.xlabel("Residual (prediction - actual)")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Errors")
plt.tight_layout()
plt.savefig(residual_hist_path, dpi=150)
plt.close()
print(f"Saved residual histogram to {residual_hist_path}")
