from ucimlrepo import fetch_ucirepo
import numpy as np
import pandas as pd
import statsmodels.api as sm


TEST_START, TEST_END = 500, 630  # rows 501-630 (0-based 500:630)


def mse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def r2_variance_explained(y_true, y_pred):
    """R² = 1 - MSE / Var(observed)."""
    y_true = np.asarray(y_true).reshape(-1)
    var_obs = float(np.var(y_true))
    return float(1.0 - mse(y_true, y_pred) / var_obs)


def fit_multivariate_ols_statsmodels(X_train, y_train, add_intercept=True):
    """
    Fit a multivariate linear regression model on training data using statsmodels OLS.

    Returns the fitted statsmodels results object, which supports statistical analysis
    including coefficient standard errors, t-stats, and p-values.
    """
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(np.asarray(X_train))

    y_train = np.asarray(y_train).reshape(-1)

    X_design = X_train
    if add_intercept:
        X_design = sm.add_constant(X_design, has_constant="add")

    model = sm.OLS(y_train, X_design)
    results = model.fit()
    return results


def evaluate_statsmodels_results(results, X, y, add_intercept=True):
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X))
    y = np.asarray(y).reshape(-1)

    X_design = X
    if add_intercept:
        X_design = sm.add_constant(X_design, has_constant="add")

    y_pred = results.predict(X_design)
    return {
        "mse": mse(y, y_pred),
        "r2": r2_variance_explained(y, y_pred),
    }


def print_model_component_stats(results):
    """
    Print coefficient-level inference (t-stats and p-values).
    The full `results.summary()` also includes these.
    """
    coef_table = pd.DataFrame(
        {
            "coef": results.params,
            "std_err": results.bse,
            "t": results.tvalues,
            "p>|t|": results.pvalues,
        }
    )
    print(coef_table.to_string())


def normalize_fit_transform(X_train: pd.DataFrame):
    """Min-max normalize features using TRAIN min/range (Part A style)."""
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(np.asarray(X_train))
    x_min = X_train.min(axis=0)
    x_max = X_train.max(axis=0)
    x_range = (x_max - x_min).replace(0, 1.0)
    Xn = (X_train - x_min) / x_range
    return Xn, x_min, x_range


def normalize_transform(X: pd.DataFrame, x_min: pd.Series, x_range: pd.Series):
    """Apply previously fit TRAIN min/range to another split (no leakage)."""
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X))
    return (X - x_min) / x_range


def log1p_transform(X: pd.DataFrame):
    """Log-transform features as log(X + 1) to avoid log(0)."""
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X))
    return np.log(X + 1.0)


def print_feature_pvalues(results, feature_names):
    """Print p-values for input features only (exclude intercept/const)."""
    p = results.pvalues
    for name in feature_names:
        print(f"{name}: {p[name]}")


def build_coef_table(results, feature_names):
    """Build a consistent coefficient stats table for const + features."""
    conf = results.conf_int()
    conf.columns = ["ci_0.025", "ci_0.975"]

    df = pd.DataFrame(
        {
            "coef": results.params,
            "std_err": results.bse,
            "t": results.tvalues,
            "p>|t|": results.pvalues,
        }
    ).join(conf, how="left")

    order = []
    if "const" in df.index:
        order.append("const")
    order.extend([f for f in feature_names if f in df.index])
    return df.loc[order]


def report_ols_results(label, results, feature_names, X_train_eval, y_train_eval, X_test_eval, y_test_eval):
    """Print stats + metrics in one consistent format."""
    print(f"=== {label} ===")
    print()

    coef_df = build_coef_table(results, feature_names)
    print(coef_df.round(6).to_string())
    print()

    train_metrics = evaluate_statsmodels_results(results, X_train_eval, y_train_eval, add_intercept=True)
    test_metrics = evaluate_statsmodels_results(results, X_test_eval, y_test_eval, add_intercept=True)
    metrics_df = pd.DataFrame(
        [
            {"split": "train", **train_metrics},
            {"split": "test", **test_metrics},
        ]
    )
    print(metrics_df.round(6).to_string(index=False))
    print()


def main():
    # Fetch dataset (Concrete Compressive Strength)
    concrete = fetch_ucirepo(id=165)
    X = concrete.data.features  # pandas DataFrame
    y = concrete.data.targets   # pandas DataFrame (single column)

    # Raw train/test split
    X_train = X.drop(X.index[TEST_START:TEST_END])
    X_test = X.iloc[TEST_START:TEST_END]
    y_train = y.drop(y.index[TEST_START:TEST_END])
    y_test = y.iloc[TEST_START:TEST_END]

    feature_names = list(X_train.columns)

    # Fit OLS on raw predictors/response (training only)
    results_raw = fit_multivariate_ols_statsmodels(X_train, y_train, add_intercept=True)
    report_ols_results(
        "Statsmodels OLS (raw X, raw y)",
        results_raw,
        feature_names,
        X_train,
        y_train,
        X_test,
        y_test,
    )

    # Fit OLS after Part A-style preprocessing of INPUT features (min-max normalization)
    X_train_n, x_min, x_range = normalize_fit_transform(X_train)
    X_test_n = normalize_transform(X_test, x_min, x_range)
    results_norm = fit_multivariate_ols_statsmodels(X_train_n, y_train, add_intercept=True)
    report_ols_results(
        "Statsmodels OLS (normalized X, raw y)",
        results_norm,
        feature_names,
        X_train_n,
        y_train,
        X_test_n,
        y_test,
    )

    # Fit OLS after log-transforming all input features: log(X + 1)
    X_train_log = log1p_transform(X_train)
    X_test_log = log1p_transform(X_test)
    results_log = fit_multivariate_ols_statsmodels(X_train_log, y_train, add_intercept=True)
    report_ols_results(
        "Statsmodels OLS (log1p X, raw y)",
        results_log,
        feature_names,
        X_train_log,
        y_train,
        X_test_log,
        y_test,
    )


if __name__ == "__main__":
    main()
