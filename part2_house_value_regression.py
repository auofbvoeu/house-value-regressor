import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import pickle
import numpy as np
import pandas as pd
import json

from sklearn.preprocessing import LabelBinarizer, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

class Regressor:
    def __init__(self, x, nb_epoch=1000, hidden_layers=[64, 32], lr=1e-3,
                 batch_size=64, dropout=0.0, l2_reg=0.0, device=None, patience=50, min_delta=1e-3):
        """
        Initialize the Regressor.

        Arguments:
            - x {pd.DataFrame} -- Raw input data (training inputs) used to determine
                preprocessing parameters and network input size.
            - nb_epoch {int} -- default number of epochs for fit (can be overridden in fit).
            - hidden_layers {list} -- sizes of hidden layers in the MLP.
            - lr {float} -- learning rate (default used to initialize optimizer during fit).
            - batch_size {int} -- default batch size used in fit.
            - dropout {float} -- dropout probability between hidden layers.
            - l2_reg {float} -- L2 regularization (weight decay) coefficient.
            - device {str or torch.device} -- 'cpu' or 'cuda' (default: cpu).
            - patience {int} -- number of epochs with no improvement after which training will be stopped.
            - min_delta {float} -- minimum percentage decrease in validation loss to qualify as an improvement.
        """
        # store hyperparameters
        self.nb_epoch = nb_epoch
        self.hidden_layers = hidden_layers
        self.lr = lr
        self.batch_size = batch_size
        self.dropout = dropout
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.l2_reg = l2_reg
        self.patience = patience
        self.min_delta = min_delta

        # internal state for early stopping
        self.patience_counter = 0
        self.best_val_loss = np.inf
        self.best_epoch = 0

        # placeholders for preprocessors (to be fitted on training data)
        self._num_cols = None
        self._cat_col = None
        self._num_scaler = None
        self._cat_binarizer = None

        # apply preprocessor on x (training=True) to determine input size
        X, _ = self._preprocessor(x, training=True)
        self.input_size = X.shape[1]
        self.output_size = 1

        # build a PyTorch MLP model
        layers = []
        in_dim = self.input_size
        for h in self.hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if self.dropout and self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, self.output_size))
        self.model = nn.Sequential(*layers).to(self.device)

        # Loss and optimizer will be constructed during fit (so hyperparams can be changed)
        self._criterion = nn.MSELoss()
        self._optimizer = None

    def _preprocessor(self, x, y=None, training=False):
        """
        Preprocess input DataFrame x and optional target y.

        Returns:
            - X_np: np.ndarray shape (n_samples, n_features)
            - y_np: np.ndarray shape (n_samples, 1) or None
        Effects:
            - if training=True, fit scalers/encoders and store them in self
            - if training=False, use stored scalers/encoders
        """
        # Accept pandas DataFrame or numpy array; labts gives DataFrame.
        if isinstance(x, pd.DataFrame):
            df = x.copy()
        else:
            # If it's numpy array, convert to DataFrame with generic column names
            df = pd.DataFrame(x)

        # Identify categorical and numeric columns (dataset specifics)
        # Dataset as given in spec: 'ocean_proximity' (or similar). We'll locate any column with 'ocean' substring.
        cat_cols = [c for c in df.columns if 'ocean' in c.lower() or df[c].dtype == object]
        # For this dataset we only expect one categorical col; choose first if found
        cat_col = cat_cols[0] if len(cat_cols) > 0 else None
        num_cols = [c for c in df.columns if c != cat_col]

        # Save column lists when training
        if training:
            self._num_cols = num_cols
            self._cat_col = cat_col

        # Align to stored columns for inference
        if not training:
            if self._num_cols is not None:
                # If input columns differ, select those that were present during training
                # but allow extra columns to be ignored
                num_cols = [c for c in self._num_cols if c in df.columns]
                if self._cat_col is not None and self._cat_col not in df.columns:
                    # If categorical column missing at test time, create with all 'missing'
                    df[self._cat_col] = 'missing'

        # Handle missing values
        # Numerical: fill with median (robust)
        for c in num_cols:
            if df[c].isnull().any():
                med = df[c].median()
                df[c] = df[c].fillna(med)

        # Categorical: fill with 'missing'
        if cat_col is not None:
            if df[cat_col].isnull().any():
                df[cat_col] = df[cat_col].fillna('missing')

        # Extract numeric data
        X_num = df[num_cols].astype(float).values if len(num_cols) > 0 else np.zeros((len(df), 0))

        # Fit or apply MinMaxScaler
        if training:
            self._num_scaler = MinMaxScaler()
            if X_num.shape[1] > 0:
                X_num = self._num_scaler.fit_transform(X_num)
        else:
            if self._num_scaler is None:
                raise RuntimeError("Preprocessor was not fitted (no num_scaler found). Call with training=True on training data first.")
            if X_num.shape[1] > 0:
                # If the incoming df lacks some numeric columns, MinMaxScaler expects same number of features
                X_num = self._num_scaler.transform(X_num)

        # Categorical one-hot
        if cat_col is not None:
            X_cat_raw = df[cat_col].astype(str).values
            if training:
                self._cat_binarizer = LabelBinarizer(sparse_output=False)
                X_cat = self._cat_binarizer.fit_transform(X_cat_raw)
                # LabelBinarizer returns shape (n,1) for binary -> make 2D consistent
                if X_cat.ndim == 1:
                    X_cat = X_cat.reshape(-1, 1)
            else:
                if self._cat_binarizer is None:
                    raise RuntimeError("Preprocessor was not fitted (no cat_binarizer found). Call with training=True on training data first.")
                # For unseen categories, LabelBinarizer will raise. To handle unseen categories safely,
                # we map unknown to all-zero vector.
                # We try transform and catch ValueError.
                try:
                    X_cat = self._cat_binarizer.transform(X_cat_raw)
                    if X_cat.ndim == 1:
                        X_cat = X_cat.reshape(-1, 1)
                except Exception:
                    # fallback: create zeros of appropriate shape
                    n_bin = len(self._cat_binarizer.classes_)
                    X_cat = np.zeros((len(df), n_bin))
        else:
            X_cat = np.zeros((len(df), 0))

        # Concatenate numeric and categorical features
        X_all = np.hstack([X_num, X_cat]) if X_num.size and X_cat.size else (X_num if X_cat.size == 0 else X_cat)

        # Prepare y if provided
        y_np = None
        if y is not None:
            if isinstance(y, pd.DataFrame) or isinstance(y, pd.Series):
                y_np = y.values.reshape(-1, 1).astype(float)
            elif isinstance(y, np.ndarray):
                y_np = y.reshape(-1, 1).astype(float)
            else:
                # If not recognized, try to convert
                y_np = np.array(y).reshape(-1, 1).astype(float)

        return X_all, y_np

    def fit(self, x, y, verbose=False, validation_data=None):
        """
        Train the regressor on (x, y).

        Arguments:
            - x {pd.DataFrame}
            - y {pd.DataFrame or np.ndarray}
            - verbose {bool}
            - validation_data {tuple} -- optional (X_val, y_val) for validation
        Returns:
            self
        """
        # Preprocess (fit on training data)
        X_np, y_np = self._preprocessor(x, y=y, training=True)

        # Convert to tensors
        X_tensor = torch.tensor(X_np, dtype=torch.float32)
        y_tensor = torch.tensor(y_np, dtype=torch.float32)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Optimizer with weight decay (L2 regularization)
        self._optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.l2_reg)

        self.training_losses = []
        self.validation_losses = []

        # Preprocess validation data if provided
        if validation_data is not None:
            X_val_og, y_val_og = validation_data
            X_val, y_val = self._preprocessor(X_val_og, y_val_og, training=False)
            X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(self.device)
            y_val_tensor = torch.tensor(y_val, dtype=torch.float32).to(self.device)

        # Reset early stopping state
        self.patience_counter = 0
        self.best_val_loss = np.inf
        self.best_epoch = 0

        # Set model to training mode
        self.model.train()

        # Training loop
        for epoch in range(self.nb_epoch):
            epoch_train_losses = []

            for Xb, Yb in loader:
                Xb = Xb.to(self.device)
                Yb = Yb.to(self.device)

                self._optimizer.zero_grad()
                preds = self.model(Xb)
                loss = self._criterion(preds, Yb)
                loss.backward()
                self._optimizer.step()

                epoch_train_losses.append(loss.item())

            # Store train loss
            mean_train_loss = float(np.mean(epoch_train_losses))
            self.training_losses.append(mean_train_loss)

            # Compute validation loss
            if validation_data is not None:
                # Use the pre-processed tensors
                val_preds = self.model(X_val_tensor) 
                val_loss = self._criterion(val_preds, y_val_tensor)
                self.validation_losses.append(val_loss.item())

            if verbose:
                if validation_data is None:
                    print(f"Epoch {epoch+1}/{self.nb_epoch} - train loss: {mean_train_loss:.4f}")
                else:
                    print(f"Epoch {epoch+1}/{self.nb_epoch} - train loss: {mean_train_loss:.4f}, val loss: {val_loss.item():.4f}")

            # Early stopping check
            if validation_data is not None:
                current_val_loss = val_loss.item()
                if current_val_loss < self.best_val_loss * (1.0 - self.min_delta):
                    self.best_val_loss = current_val_loss
                    self.patience_counter = 0
                    self.best_epoch = epoch + 1  # Record the best epoch
                else:
                    self.patience_counter += 1
                
                if self.patience_counter >= self.patience:
                    print(f"Early stopping triggered at epoch {epoch+1}. Best epoch was {self.best_epoch} with val_loss: {self.best_val_loss:.4f}")
                    break

        return self

    def predict(self, x):
        """
        Predict outputs for input x (pandas DataFrame or numpy array).
        Returns an np.ndarray of shape (n_samples, 1)
        """
        X_np, _ = self._preprocessor(x, training=False)
        X_tensor = torch.tensor(X_np, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_tensor).cpu().numpy().reshape(-1, 1)
        return preds

    def score(self, x, y):
        """
        Compute MSE on (x, y). Returns float.
        """
        preds = self.predict(x)
        # y may be DataFrame / Series / ndarray
        if isinstance(y, pd.DataFrame) or isinstance(y, pd.Series):
            y_np = y.values.reshape(-1, 1)
        else:
            y_np = np.array(y).reshape(-1, 1)
        mse = root_mean_squared_error(y_np, preds)
        return float(mse)


def save_regressor(trained_model):
    """ Save the trained regressor model in part2_model.pickle. """
    with open('part2_model.pickle', 'wb') as target:
        pickle.dump(trained_model, target)
    print("\nSaved model in part2_model.pickle\n")


def load_regressor():
    """ Load the trained regressor model in part2_model.pickle. """
    with open('part2_model.pickle', 'rb') as target:
        trained_model = pickle.load(target)
    print("\nLoaded model in part2_model.pickle\n")
    return trained_model


def perform_hyperparameter_search(x, y, val_fraction=0.2, grid=None, verbose=True, device=None):
    """
    Hyper-parameter grid search with training & validation curves.

    Returns:
        - best_params
        - best_regressor (trained on full data)
        - best_train_curve (list of train losses from the search run)
        - best_val_curve   (list of val losses from the search run)
    """
    if grid is None:
        grid = {
            'hidden_layers': [[32,16], [256,128,128,64]],
            'lr': [1e-1, 1e-2],
            'batch_size': [32,64,128],
            'nb_epoch': [500],
            'l2_reg': [0, 1e-3, 1e-4],
            'dropout': [0.0, 0.2, 0.5]
        }

    # Train/validation split for search
    X_train, X_val, y_train, y_val = train_test_split(x, y, test_size=val_fraction, random_state=42)

    # Baseline comparison for model performance
    y_train_std = y_train.std()
    y_val_values = y_val.values
    val_median = float(np.median(y_val_values))
    baseline_val_preds = np.full_like(y_val_values, val_median)
    baseline_val_rmse = root_mean_squared_error(y_val_values, baseline_val_preds)
    print(f"y_train standard deviation: {y_train_std}")
    print(f"y_val median: {val_median}")
    print(f"validation baseline RMSE (median): {baseline_val_rmse}")
    baseline_info = {
        "validation_median": val_median,
        "validation_baseline_rmse": float(baseline_val_rmse),
    }

    best_rmse = float('inf')
    best_params = None
    best_regressor = None

    best_train_curve = None
    best_val_curve = None

    import itertools
    keys = list(grid.keys())

    collected_results = [] if verbose else None

    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        if verbose:
            print("Testing params:", params)

        reg = Regressor(
            X_train,
            nb_epoch=params.get('nb_epoch', 50),
            hidden_layers=params.get('hidden_layers', [64, 32]),
            lr=params.get('lr', 1e-3),
            batch_size=params.get('batch_size', 64),
            dropout=params.get('dropout', 0.0),
            l2_reg=params.get('l2_reg', 0.0),
            device=device
        )

        # Train
        reg.fit(
            X_train, y_train,
            verbose=False,
            validation_data=(X_val, y_val)
        )

        # Compute validation RMSE
        rmse = reg.score(X_val, y_val)
        if verbose:
            print(f"Validation RMSE = {rmse:.6f}")
            collected_results.append({
                "params": params,
                "rmse": float(rmse),
            })

        # Check if best
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = params
            best_regressor = reg

            # store curves from this run
            best_train_curve = reg.training_losses
            best_val_curve   = reg.validation_losses
    
    if verbose and collected_results:
        results_path_txt = "hyperparameter_results.txt"
        with open(results_path_txt, "w") as fp:
            fp.write(
                "Validation baseline (median)\n"
                f"  Median value: {baseline_info['validation_median']:.6f}\n"
                f"  RMSE: {baseline_info['validation_baseline_rmse']:.6f}\n\n"
            )
            for entry in collected_results:
                fp.write(f"{entry['params']} -> RMSE: {entry['rmse']:.6f}\n")
        print(f"Saved hyperparameter search results to {results_path_txt}")

        results_path_json = "hyperparameter_results.json"
        json_payload = {
            "validation_baseline": baseline_info,
            "results": collected_results,
        }
        with open(results_path_json, "w") as fp:
            json.dump(json_payload, fp, indent=2)
        print(f"Saved hyperparameter search results to {results_path_json}")

    # Retrain best model on full data
    if best_params is not None:
        if verbose:
            print("Retraining best model on full data with params:", best_params)
        
        # Get the optimal number of epochs found during the search
        optimal_epochs = best_regressor.best_epoch
        # If early stopping never triggered (or best was epoch 0), use the full epoch count
        if optimal_epochs == 0:
            optimal_epochs = best_params.get('nb_epoch', 50)
        
        if verbose:
            print(f"Using optimal epochs found: {optimal_epochs}")

        final_reg = Regressor(
            x,
            nb_epoch=optimal_epochs,
            hidden_layers=best_params.get('hidden_layers', [64, 32]),
            lr=best_params.get('lr', 1e-3),
            batch_size=best_params.get('batch_size', 64),
            dropout=best_params.get('dropout', 0.0),
            l2_reg=best_params.get('l2_reg', 0.0),
            device=device
        )

        final_reg.fit(
            x, y,
            verbose=False
        )

        best_regressor = final_reg

    if best_regressor is not None:
        setattr(best_regressor, "validation_baseline", baseline_info)

    return best_params, best_regressor, best_train_curve, best_val_curve



def example_main():
    output_label = "median_house_value"
    data = pd.read_csv("housing.csv")

    x_train = data.loc[:, data.columns != output_label]
    y_train = data.loc[:, [output_label]]

    regressor = Regressor(x_train, nb_epoch=10, hidden_layers=[64, 32], lr=1e-3, batch_size=128)
    regressor.fit(x_train, y_train, verbose=True)
    save_regressor(regressor)

    error = regressor.score(x_train, y_train)
    print(f"\nRegressor MSE on training data: {error}\n")

if __name__ == "__main__":
    example_main()
