import pandas as pd

try:
    # This import is necessary for the iterative imputer since it is experimental in the sklearn library
    # It has to go before the iterativeImputer
    from sklearn.experimental import enable_iterative_imputer
except ImportError:
    raise ImportError("Unable to import iterative imputer.")
from sklearn.impute import IterativeImputer


def mice_input(
        df: pd.DataFrame,
        columns: list,
        max_iter: int = 10,
        random_state: int = 42,
        estimator=None,
) -> pd.DataFrame:
    """
    Perform Multivariate Imputation by Chained Equations (MICE) on the
    specified columns of a DataFrame and return a new, imputed DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The input dataframe containing missing values.
    columns : list
        List of column names to impute. Must be numeric (or numeric-castable)
        columns — MICE via IterativeImputer works on numeric data.
    max_iter : int, default=10
        Number of imputation rounds to perform before returning the
        final imputed values.
    random_state : int, default=42
        Seed for reproducibility.
    estimator : sklearn estimator, optional
        The regressor used to model each column as a function of the
        others. Defaults to BayesianRidge (sklearn's default) if None.
        Pass e.g. RandomForestRegressor() for a non-linear alternative.

    Returns
    -------
    pd.DataFrame
        A copy of the original dataframe with the specified columns
        imputed. Non-specified columns are left untouched.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in dataframe: {missing}")

    df_out = df.copy()

    # For simplicity, I choose not to pass any estimator
    imputer = IterativeImputer(
        estimator=estimator,
        max_iter=max_iter,
        random_state=random_state,
        sample_posterior=False,
    )

    imputed_values = imputer.fit_transform(df_out[columns])

    df_out[columns] = imputed_values
    return df_out
