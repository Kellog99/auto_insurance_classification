import logging
import os
from pprint import pprint

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from evaluation.evaluate import cross_val
from ingestion.ingestion import load_csv, inspect_data
from ingestion.parsers import get_argparser, AnalysisOptions
from plot.plot_information import plot_information, plot_boxplot
from process.cleaning import cleaning
from training.nn_training_pipeline import nn_training_pipeline, ModelParameters
from training.training import build_pipeline

# these are the numerical columns that are extracted from the dataset
# The reasons are explained in the README
NUMERICAL_COLUMNS = [
    'AGE',
    'BLUEBOOK',
    'CAR_AGE',
    'CLM_FREQ',
    'HOMEKIDS',
    'HOME_VAL',
    'INCOME',
    'KIDSDRIV',
    'MVR_PTS',
    'OLDCLAIM',
    'TARGET_AMT',
    'TRAVTIME',
    'TIF',
    'YOJ'
]

if __name__ == "__main__":
    options: AnalysisOptions = get_argparser()

    if options.random_state:
        torch.manual_seed(options.random_state)
        np.random.seed(options.random_state)

    if options.inspect:
        print(f"Configuration file:")
        pprint(options.model_dump())
    ################## 0. Logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("pipeline")

    ############################ TRAIN ############################
    # 3. TRAINING
    if options.training_data is None:
        raise ValueError("It is necessary to give the path to the dataset")

    # 1. INGESTION -----------------------------------------------------
    train_df = load_csv(
        path=options.training_data,
        index_col=0
    )

    # in this part it will be considered only the inspection part only
    if options.inspect:
        inspect_data(
            df=train_df,
            name="train (raw)",
            log=log
        )

    CATEGORICAL_COLUMNS = [col for col in train_df.columns if col not in NUMERICAL_COLUMNS]

    # 2. CLEANING
    # The dataset has numerical columns before the categorical one
    train_df: pd.DataFrame = cleaning(
        dataframe=train_df,
        numerical_columns=NUMERICAL_COLUMNS,
        random_state=options.random_state,
        normalization="min-max",
        save=True,
        output_path=os.path.join(options.out_path, "train.csv"),
    )

    if options.inspect:
        inspect_data(
            df=train_df,
            name="Train dataset polished",
            log=log
        )

    # 3. DATASET VISUALIZATION
    if options.plot_distribution:
        plot_information(
            df=train_df.copy(),
            numerical_columns=NUMERICAL_COLUMNS,
            categorical_columns=CATEGORICAL_COLUMNS,
            output_path=options.out_path,
        )
        plot_boxplot(
            df=train_df,
            output_path=options.out_path,
            columns=NUMERICAL_COLUMNS
        )

    # list of all the CATEGORICAL columns without the target CATEGORICAL column
    categorical_columns = CATEGORICAL_COLUMNS.copy()
    categorical_columns.remove("TARGET_FLAG")
    # list of all the NUMERICAL columns without the target NUMERICAL column
    numerical_columns = NUMERICAL_COLUMNS.copy()
    numerical_columns.remove("TARGET_AMT")
    # 3.1 splitting the training dataset into traing/validation
    # ratio: 90/10

    train, val, = train_test_split(
        train_df,
        test_size=0.2,
        random_state=options.random_state,
    )
    X_train = train_df.drop(columns=["TARGET_FLAG", "TARGET_AMT"])
    y_train = train_df[["TARGET_FLAG"]]

    # Training models
    for model_name in ["logistic", "random_forest", "xgboost", "nn"]:
        if model_name != "nn":
            pipeline = build_pipeline(
                model_name=model_name,
                max_iters=1000,
                random_state=options.random_state,
                n_estimators=options.n_estimators,
                scale_pos_weight=3.0
            )

            # 4. EVALUATION -------------------------------------------------------

            cross_val(
                pipeline=pipeline,
                X_train=X_train,
                y_train=y_train.values.flatten(),
                log=log,
                plot=True,
                name=model_name,
                output_path=options.out_path,
                cv_folds=20,
                random_state=options.random_state
            )
        else:

            cat_cardinalities: list[int] = [len(train_df[col].unique()) for col in categorical_columns]

            # These are all the parameters that are functional for instantiating the model and training it
            model_parameters = ModelParameters(
                hidden_dims=options.hidden_dims,
                categorical_cardinalities=cat_cardinalities,
                lr=options.lr,
                epochs=options.num_epochs,
                batch_size=options.batch_size,
            )
            nn_training_pipeline(
                df_train=train,
                df_val=val,
                numerical_columns=numerical_columns,
                categorical_columns=categorical_columns,
                target_columns=["TARGET_FLAG"],
                model_parameters=model_parameters,
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                output_path=options.out_path,
                log=log
            )

