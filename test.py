import pandas as pd
import torch
from scipy import stats

from inference.inference import test_models
from ingestion.ingestion import load_csv
from ingestion.parsers import AnalysisOptions, get_argparser
from main import NUMERICAL_COLUMNS
from process.cleaning import cleaning

if __name__ == "__main__":
    options: AnalysisOptions = get_argparser()
    if options.test_data is None:
        raise ValueError("Invalid test_data. Expected a string")

    if options.test_data is None:
        raise ValueError("It is necessary to pass the path to the test data")
    if options.out_path is None:
        raise ValueError("Invalid out_path. Expected a string")

    test_df: pd.DataFrame = load_csv(
        path=options.test_data,
        index_col=0
    )

    # categorical variables
    categorical_columns = [col for col in test_df.columns if col not in NUMERICAL_COLUMNS]
    numerical_columns = [col for col in NUMERICAL_COLUMNS if col != "TARGET_AMT"]

    test_df.drop(
        columns=["TARGET_FLAG", "TARGET_AMT"],
        inplace=True
    )
    # cleaning the dataset
    test_df = cleaning(
        dataframe=test_df,
        numerical_columns=numerical_columns,
        random_state=options.random_state,
        normalization="mean",
        save=False
    )

    if options.training_data is not None:
        # in this case it is performed a ks test over all the variables
        train_df: pd.DataFrame = load_csv(
            path=options.training_data,
            index_col=0
        )
        # cleaning the dataset
        train_df = cleaning(
            dataframe=train_df,
            numerical_columns=numerical_columns,
            random_state=options.random_state,
            normalization="mean",
            save=False
        )

        for col in numerical_columns:
            x_train = list(train_df[col].values)
            x_test = list(test_df[col].values)
            res = stats.kstest(
                x_train,
                x_test,
                alternative="two-sided")
            print(f"{col} p_value = {res.pvalue}")

    # The thresholds are the one in the readme that were computed before
    test_models(
        test_path=options.test_data,
        numerical_columns=[col for col in NUMERICAL_COLUMNS if col != "TARGET_AMT"],
        random_state=options.random_state,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        output_path=options.out_path,
        thresholds={
            "logistic": 0.787786,
            "random_forest": 0.443333,
            "xgboost": 0.207764,
            "nn": 0.721962
        }
    )
