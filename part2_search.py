from part2_house_value_regression import perform_hyperparameter_search, save_regressor
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt


# Load data
data = pd.read_csv("housing.csv")
x = data.loc[:, data.columns != "median_house_value"]
y = data.loc[:, ["median_house_value"]]

# Split into 80% (for search/training) and 20% (held-out test)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Run hyperparameter search on the 80% training set
best_params, best_model, train_curve, val_curve = perform_hyperparameter_search(
    x_train, y_train,
    val_fraction=0.2,
    verbose=True
)

print("Best hyperparameters:", best_params)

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


# Save the best model to part2_model.pickle
save_regressor(best_model)


# Display Loss Plot
plt.plot(train_curve, label="Training loss")
plt.plot(val_curve, label="Validation loss")
plt.title("Best model training/validation curves")
plt.legend()
plt.show()

