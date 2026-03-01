from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Show full table output (no truncation of rows or columns)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)

# fetch dataset 
concrete_compressive_strength = fetch_ucirepo(id=165) 
  
# data (as pandas dataframes)
X = concrete_compressive_strength.data.features
y = concrete_compressive_strength.data.targets

# Train/test split: rows 501-630 (0-based 500:630) = 130 test; remainder = 900 train.
# Model parameters must only be learned from training data.
TEST_START, TEST_END = 500, 630  # 0-based indices for rows 501-630
X_train = X.drop(X.index[TEST_START:TEST_END])
X_test = X.iloc[TEST_START:TEST_END]
y_train = y.drop(y.index[TEST_START:TEST_END])
y_test = y.iloc[TEST_START:TEST_END]
assert len(X_train) == 900 and len(X_test) == 130, "Train=900, Test=130"

# # --- Summary statistics (central tendency, range) ---
# # Combine features and target for full summary
# data = X.copy()
# target_col = y.columns[0]
# data[target_col] = y.values
# print("Summary statistics (central tendency and range):")
# print(data.describe().round(4))
# # Explicit central tendency and range
# summary = data.agg(["mean", "median", "min", "max", "std"]).round(4)
# summary.index = ["mean", "median", "min", "max", "std"]
# print("\nCentral tendency and range:")
# print(summary)

# # --- Distribution (histograms) ---
# import matplotlib.pyplot as plt
# ncols = data.shape[1]
# nrows = (ncols + 2) // 3
# fig, axes = plt.subplots(nrows, 3, figsize=(10, 2.5 * nrows))
# axes = axes.flatten()
# for i, col in enumerate(data.columns):
#     axes[i].hist(data[col], bins=30, edgecolor="black", alpha=0.7)
#     axes[i].set_title(col)
#     axes[i].set_ylabel("Count")
# for j in range(i + 1, len(axes)):
#     axes[j].set_visible(False)
# plt.suptitle("Feature and target distributions", fontsize=12)
# plt.tight_layout()
# plt.savefig("distributions.png", dpi=150, bbox_inches="tight")
# plt.show()

# # --- Correlations (Pearson) ---
# corr = data.corr(method="pearson")  # default; linear correlation in [-1, 1]
# print("\nCorrelation matrix (Pearson, features and target):")
# print(corr.round(4))
# # Correlation of each variable with target
# print(f"\nCorrelation of each variable with {target_col}:")
# print(corr[target_col].drop(target_col).sort_values(key=abs, ascending=False).round(4))

# # Correlation heatmap
# fig, ax = plt.subplots(figsize=(8, 6))
# im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
# ax.set_xticks(range(len(corr.columns)))
# ax.set_yticks(range(len(corr.columns)))
# ax.set_xticklabels(corr.columns, rotation=45, ha="right")
# ax.set_yticklabels(corr.columns)
# for i in range(len(corr)):
#     for j in range(len(corr)):
#         ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
# plt.colorbar(im, ax=ax, label="Correlation")
# plt.title("Pearson correlation matrix")
# plt.tight_layout()
# plt.savefig("correlations.png", dpi=150, bbox_inches="tight")
# plt.show()

# ========== Part B: Gradient descent optimization ==========
# Linear regression with MSE; variance explained (R²) = 1 - MSE / Var(observed).
# Gradient descent implemented by hand (no sklearn for fitting).

def mse(y_true, y_pred):
    """Mean squared error."""
    return np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)

def variance_explained(y_true, y_pred):
    """R-squared: 1 - MSE / Variance(observed)."""
    y_true = np.asarray(y_true)
    var_obs = np.var(y_true)
    return 1.0 - mse(y_true, y_pred) / var_obs

def fit_univariate_model_via_gd(x, y, alpha=0.01, n_iters=10000, tol=1e-6, record_mse=False, record_every=1):
    """
    Univariate linear regression y = m*x + b via gradient descent on MSE.
    x, y: 1D arrays. Returns (m, b).
    """
    x = np.asarray(x).flatten().astype(np.float64)
    y = np.asarray(y).flatten().astype(np.float64)
    n = len(x)
    m, b = 0.0, 0.0
    mse_history = [] if record_mse else None
    for _ in range(n_iters):

        y_pred = m * x + b
        err = y - y_pred
        if record_mse and (_ % record_every == 0):
            mse_history.append(float(np.mean(err ** 2)))
        dL_dm = -(2 / n) * np.sum(err * x)
        dL_db = -(2 / n) * np.sum(err)
        m_old = m
        b_old = b
        m = m_old - alpha * dL_dm
        b = b_old - alpha * dL_db
        if (abs(m - m_old) < tol) and (abs(b - b_old) < tol):
            print("Converged after %d iterations" % _)
            break
    if record_mse:
        return m, b, mse_history
    return m, b


def save_univariate_loss_plots(feature_name, x_train_vec, y_train_vec, alpha, n_iters, record_every, prefix, label):
    """Fit one univariate model with history and save loss plots."""
    m, b, hist = fit_univariate_model_via_gd(
        x_train_vec, y_train_vec, alpha=alpha, n_iters=n_iters, record_mse=True, record_every=record_every
    )
    save_mse_plot(
        hist,
        filename=f"{prefix}_loss.png",
        title=f"{label} ({feature_name}): MSE over iterations",
        record_every=record_every,
    )
    save_mse_plot(
        hist,
        filename=f"{prefix}_loss_log.png",
        title=f"{label} ({feature_name}): MSE over iterations (log scale)",
        record_every=record_every,
        logy=True,
    )
    save_mse_plot(
        hist,
        filename=f"{prefix}_loss_clipped.png",
        title=f"{label} ({feature_name}): MSE over iterations (clipped)",
        record_every=record_every,
        clip_top_quantile=0.95,
    )
    return float(m), float(b)

def fit_multivariate_model_via_gd(X, y, alpha=0.01, n_iters=10000, tol=1e-6, record_mse=False, record_every=1):
    """
    Multivariate linear regression y = X @ w + b via gradient descent on MSE.
    X: (n, p), y: (n,). Returns (w, b) with w shape (p,).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).flatten().astype(float)
    if X.ndim == 1:
        # Interpret 1D X as a single sample with p features.
        X = X.reshape(1, -1)
    n, p = X.shape
    w = np.ones(p)
    b = 1.0
    mse_history = [] if record_mse else None
    for _ in range(n_iters):

        # Print progress every 1000 iterations
        # if _ % 1000 == 0:
        #     print(f"Multivariate: Iteration {_} of {n_iters}")

        y_pred = X @ w + b
        err = y - y_pred
        if record_mse and (_ % record_every == 0):
            mse_history.append(float(np.mean(err ** 2)))
        dL_dw = -(2 / n) * (X.T @ err)
        dL_db = -(2 / n) * np.sum(err)
        w_old = w
        b_old = b
        w = w_old - alpha * dL_dw
        b = b_old - alpha * dL_db
        if (np.all(abs(w - w_old) < tol)) and (abs(b - b_old) < tol):
            print("Converged after %d iterations" % _)
            break
    if record_mse:
        return w, b, mse_history
    return w, b


def multivariate_gd_single_step(x, y, w, b, alpha=0.1):
    """
    Perform ONE gradient-descent update for multivariate linear regression on ONE sample.
    Uses the same MSE gradient convention as fit_multivariate_model_via_gd().
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    w = np.asarray(w, dtype=float).reshape(-1)
    y = float(np.asarray(y).reshape(-1)[0])
    b = float(b)

    if x.shape[0] != w.shape[0]:
        raise ValueError(f"x and w must have same length, got {x.shape[0]} and {w.shape[0]}")

    y_pred = float(x @ w + b)
    err = y - y_pred
    # n = 1 sample
    dL_dw = -(2.0 / 1.0) * (x * err)
    dL_db = -(2.0 / 1.0) * err
    w_new = w - alpha * dL_dw
    b_new = b - alpha * dL_db
    return w_new, b_new


def normalize_fit_transform(X):
    """Min-max normalize using train min/max; apply to train and test via normalize_transform."""
    X_arr = np.asarray(X)
    x_min = np.array(np.min(X_arr, axis=0), dtype=float)
    x_max = np.array(np.max(X_arr, axis=0), dtype=float)
    x_range = x_max - x_min
    # Avoid divide-by-zero for constant features
    x_range = np.where(x_range == 0.0, 1.0, x_range)
    X_n = (X_arr - x_min) / x_range
    if hasattr(X, "columns"):
        X_n = pd.DataFrame(X_n, columns=X.columns, index=X.index)
    return X_n, x_min, x_range


def normalize_transform(X, x_min, x_range):
    """Apply previously fit train min/range for min-max normalization."""
    X_arr = np.asarray(X)
    X_n = (X_arr - x_min) / x_range
    if hasattr(X, "columns"):
        X_n = pd.DataFrame(X_n, columns=X.columns, index=X.index)
    return X_n


def fit_univariate_models(X_train, y_train, alpha=0.01, n_iters=10000):
    """Fit one (m,b) univariate model per feature using training data only."""
    y_tr = np.asarray(y_train).flatten()

    if hasattr(X_train, "columns"):
        feature_names = list(X_train.columns)
        X_tr = X_train[feature_names].to_numpy()
    else:
        X_tr = np.asarray(X_train)
        if X_tr.ndim == 1:
            X_tr = X_tr.reshape(-1, 1)
        feature_names = [f"x{j}" for j in range(X_tr.shape[1])]

    models = []
    for j, name in enumerate(feature_names):
        x_tr = X_tr[:, j]
        m, b = fit_univariate_model_via_gd(x_tr, y_tr, alpha=alpha, n_iters=n_iters)
        models.append({"feature": name, "m": float(m), "b": float(b)})
    return models


def evaluate_univariate_models(models, X, y):
    """Apply pre-fit univariate models to X,y and compute MSE/R² per feature."""
    y_arr = np.asarray(y).flatten()
    feature_names = [m["feature"] for m in models]

    if hasattr(X, "columns"):
        X_arr = X[feature_names].to_numpy()
    else:
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

    rows = []
    for j, model in enumerate(models):
        m = model["m"]
        b = model["b"]
        x = X_arr[:, j]
        y_pred = m * x + b
        rows.append(
            {
                "feature": model["feature"],
                "m": m,
                "b": b,
                "mse": mse(y_arr, y_pred),
                "r2": variance_explained(y_arr, y_pred),
            }
        )
    return rows






def report_univariate_results(models, X_train_eval, y_train_eval, X_test_eval, y_test_eval):
    """Print per-feature train/test metrics for pre-fit univariate models."""
    train_rows = evaluate_univariate_models(models, X_train_eval, y_train_eval)
    test_rows = evaluate_univariate_models(models, X_test_eval, y_test_eval)

    df_tr = pd.DataFrame(train_rows).rename(columns={"mse": "mse_train", "r2": "r2_train"})
    df_te = pd.DataFrame(test_rows)[["feature", "mse", "r2"]].rename(
        columns={"mse": "mse_test", "r2": "r2_test"}
    )
    df = df_tr.merge(df_te, on="feature", how="left")
    print(df[["feature", "m", "b", "mse_train", "r2_train", "mse_test", "r2_test"]].round(4).to_string(index=False))


def fit_multivariate_model(X_train, y_train, alpha=0.01, n_iters=10000):
    """Fit one multivariate linear model on training data only."""
    y_tr = np.asarray(y_train).flatten()

    if hasattr(X_train, "columns"):
        feature_names = list(X_train.columns)
        X_tr = X_train[feature_names].to_numpy()
    else:
        X_tr = np.asarray(X_train)
        if X_tr.ndim == 1:
            X_tr = X_tr.reshape(-1, 1)
        feature_names = [f"x{j}" for j in range(X_tr.shape[1])]

    w, b = fit_multivariate_model_via_gd(X_tr, y_tr, alpha=alpha, n_iters=n_iters)
    return {"feature": feature_names, "w": np.asarray(w, dtype=float), "b": float(b), "mse_history": None}


def fit_multivariate_model_with_history(X_train, y_train, alpha=0.01, n_iters=10000, record_every=1):
    """Fit multivariate model on training data and record MSE over iterations."""
    y_tr = np.asarray(y_train).flatten()

    if hasattr(X_train, "columns"):
        feature_names = list(X_train.columns)
        X_tr = X_train[feature_names].to_numpy()
    else:
        X_tr = np.asarray(X_train)
        if X_tr.ndim == 1:
            X_tr = X_tr.reshape(-1, 1)
        feature_names = [f"x{j}" for j in range(X_tr.shape[1])]

    w, b, mse_history = fit_multivariate_model_via_gd(
        X_tr, y_tr, alpha=alpha, n_iters=n_iters, record_mse=True, record_every=record_every
    )
    return {"feature": feature_names, "w": np.asarray(w, dtype=float), "b": float(b), "mse_history": mse_history}


def save_mse_plot(mse_history, filename, title, record_every=1, logy=False, clip_top_quantile=None):
    """Save an MSE-vs-iteration plot for a recorded history."""
    if mse_history is None or len(mse_history) == 0:
        return
    if record_every is None or record_every < 1:
        record_every = 1
    iters = [i * record_every for i in range(len(mse_history))]
    plt.figure(figsize=(8, 4))
    plt.plot(iters, mse_history, linewidth=1)
    plt.xlabel(f"Iteration (every {record_every} steps)")
    plt.ylabel("MSE")
    plt.title(title)
    if logy:
        # log scale makes early huge errors and later small errors both visible
        plt.yscale("log")
    if clip_top_quantile is not None:
        q = float(clip_top_quantile)
        if 0.0 < q < 1.0 and len(mse_history) >= 5:
            ymax = float(np.quantile(np.asarray(mse_history, dtype=float), q))
            if np.isfinite(ymax) and ymax > 0:
                plt.ylim(top=ymax)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def predict_multivariate(model, X):
    """Predict y for X using a fitted multivariate model."""
    feature_names = model["feature"]
    w = np.asarray(model["w"], dtype=float)
    b = float(model["b"])

    if hasattr(X, "columns"):
        X_arr = X[feature_names].to_numpy()
    else:
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
    return X_arr @ w + b


def evaluate_multivariate_model(model, X, y):
    """Compute MSE and R² for a fitted multivariate model on a dataset."""
    y_arr = np.asarray(y).flatten()
    y_pred = predict_multivariate(model, X)
    return mse(y_arr, y_pred), variance_explained(y_arr, y_pred)


def report_multivariate_results(model, X_train_eval, y_train_eval, X_test_eval, y_test_eval):
    """Print coefficients and train/test metrics for a fitted multivariate model."""
    mse_tr, r2_tr = evaluate_multivariate_model(model, X_train_eval, y_train_eval)
    mse_te, r2_te = evaluate_multivariate_model(model, X_test_eval, y_test_eval)

    coef_df = pd.DataFrame({"feature": model["feature"], "w": model["w"]})
    print(coef_df.round(6).to_string(index=False))
    print()
    print(
        pd.DataFrame(
            [
                {
                    "b": model["b"],
                    "mse_train": mse_tr,
                    "r2_train": r2_tr,
                    "mse_test": mse_te,
                    "r2_test": r2_te,
                }
            ]
        )
        .round(6)
        .to_string(index=False)
    )



if __name__ == "__main__":
    # Q2.1 Code test 1: one-sample GD update (multivariate)
    # Start by setting all parameters to equal 1.
    # x = [3, 4, 5]
    # y = 4
    # alpha = 0.1
    # # Run exactly ONE GD update using this single sample
    # w1, b1 = fit_multivariate_model_via_gd([x], [y], alpha=alpha, n_iters=1)
    # print("Q2.1 Code test 1 (one GD step)")
    # print(f"New m_1: {w1[0]:.1f}")
    # print(f"New m_2: {w1[1]:.1f}")
    # print(f"New m_3: {w1[2]:.1f}")
    # print(f"New b:   {b1:.1f}")
    # print()

    # Q2.1 Code test 2: five-sample GD update (multivariate)
    # Start by setting all parameters to equal 1.
    # X5 = [
    #     [3, 4, 4],
    #     [4, 2, 1],
    #     [10, 2, 5],
    #     [3, 4, 5],
    #     [11, 1, 1],
    # ]
    # y5 = [3, 2, 8, 4, 5]
    # w5, b5 = fit_multivariate_model_via_gd(X5, y5, alpha=alpha, n_iters=1)
    # print("Q2.1 Code test 2 (five-sample one-step update)")
    # print(f"New m_1: {w5[0]:.2f}")
    # print(f"New m_2: {w5[1]:.2f}")
    # print(f"New m_3: {w5[2]:.2f}")
    # print(f"New b:   {b5:.2f}")
    # print()


    






    X_train_n, x_min, x_range = normalize_fit_transform(X_train)
    X_test_n = normalize_transform(X_test, x_min, x_range)

    # Univariate loss-over-iterations plots (representative feature)
    feature_to_plot = "Superplasticizer"
    y_tr_vec = np.asarray(y_train).flatten()

    # Set 1 (normalized predictors)
    m1, b1 = save_univariate_loss_plots(
        feature_name=feature_to_plot,
        x_train_vec=X_train_n[feature_to_plot].to_numpy(),
        y_train_vec=y_tr_vec,
        alpha=0.001,
        n_iters=100000,
        record_every=10,
        prefix="univariate_set1_superplasticizer",
        label="Univariate Set 1 (normalized predictors)",
    )
    print(f"Saved univariate Set 1 loss plots (m={m1:.6f}, b={b1:.6f})")

    # Set 2 (raw predictors)
    m2, b2 = save_univariate_loss_plots(
        feature_name=feature_to_plot,
        x_train_vec=X_train[feature_to_plot].to_numpy(),
        y_train_vec=y_tr_vec,
        alpha=0.0000005,
        n_iters=1000000,
        record_every=100,
        prefix="univariate_set2_superplasticizer",
        label="Univariate Set 2 (raw predictors)",
    )
    print(f"Saved univariate Set 2 loss plots (m={m2:.6f}, b={b2:.6f})")
    print()


    # print("Univariate: Set 1 (normalized)")
    # models_set1 = fit_univariate_models(X_train_n, y_train, alpha=0.001, n_iters=100000)
    # report_univariate_results(models_set1, X_train_n, y_train, X_test_n, y_test)
    print()
    print()
    print()

    # print("Univariate: Set 2 (no transform)")
    # models_set2 = fit_univariate_models(X_train, y_train, alpha=0.0000005, n_iters=10000000)
    # report_univariate_results(models_set2, X_train, y_train, X_test, y_test)


    print()
    print()
    print()

    print("Multivariate: Set 1 (normalized)")
    record_every_1 = 10
    mv_set1 = fit_multivariate_model_with_history(
        X_train_n, y_train, alpha=0.1, n_iters=100000, record_every=record_every_1
    )
    report_multivariate_results(mv_set1, X_train_n, y_train, X_test_n, y_test)

    # Loss over iterations figures (for report): Multivariate Set 1 (normalized predictors)
    save_mse_plot(
        mv_set1["mse_history"],
        filename="multivariate_set1_loss.png",
        title="Multivariate Set 1 (normalized predictors): MSE over iterations",
        record_every=record_every_1,
    )
    save_mse_plot(
        mv_set1["mse_history"],
        filename="multivariate_set1_loss_log.png",
        title="Multivariate Set 1 (normalized predictors): MSE over iterations (log scale)",
        record_every=record_every_1,
        logy=True,
    )
    save_mse_plot(
        mv_set1["mse_history"],
        filename="multivariate_set1_loss_clipped.png",
        title="Multivariate Set 1 (normalized predictors): MSE over iterations (clipped)",
        record_every=record_every_1,
        clip_top_quantile=0.95,
    )
    print("\nSaved loss curves to multivariate_set1_loss.png, multivariate_set1_loss_log.png, multivariate_set1_loss_clipped.png")

    print()
    print()
    print()

    print("Multivariate: Set 2 (no transform)")
    record_every = 10
    mv_set2 = fit_multivariate_model_with_history(X_train, y_train, alpha=0.0000005, n_iters=100000, record_every=record_every)
    report_multivariate_results(mv_set2, X_train, y_train, X_test, y_test)

    # Loss over iterations figure (for report): Multivariate Set 2 (raw predictors)
    save_mse_plot(
        mv_set2["mse_history"],
        filename="multivariate_set2_loss.png",
        title="Multivariate Set 2 (raw predictors): MSE over iterations",
        record_every=record_every,
    )
    # More readable versions:
    save_mse_plot(
        mv_set2["mse_history"],
        filename="multivariate_set2_loss_log.png",
        title="Multivariate Set 2 (raw predictors): MSE over iterations (log scale)",
        record_every=record_every,
        logy=True,
    )
    save_mse_plot(
        mv_set2["mse_history"],
        filename="multivariate_set2_loss_clipped.png",
        title="Multivariate Set 2 (raw predictors): MSE over iterations (clipped)",
        record_every=record_every,
        clip_top_quantile=0.95,
    )
    print("\nSaved loss curve to multivariate_set2_loss.png")
    print("Also saved multivariate_set2_loss_log.png and multivariate_set2_loss_clipped.png")