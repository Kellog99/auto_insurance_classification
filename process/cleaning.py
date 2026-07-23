from pathlib import Path
from typing import Optional, Literal

import pandas as pd

from ingestion.mice import mice_input

CATEGORICAL_DICT: dict[str, list[str] | list[int]] = {
    'CAR_TYPE': ['Minivan', 'z_SUV', 'Sports Car', 'Van', 'Panel Truck', 'Pickup'],
    'CAR_USE': ['Private', 'Commercial'],
    'EDUCATION': ['PhD', 'z_High School', '<High School', 'Bachelors', 'Masters'],
    'JOB': ['Professional',
            'z_Blue Collar',
            'Clerical',
            'Doctor',
            'Lawyer',
            'Manager',
            'Unemployed',
            'Home Maker',
            'Student'],
    'MSTATUS': ['z_No', 'Yes'],
    'PARENT1': ['No', 'Yes'],
    'RED_CAR': ['yes', 'no'],
    'REVOKED': ['No', 'Yes'],
    'SEX': ['M', 'z_F'],
    'TARGET_FLAG': [0, 1],
    'URBANICITY': ['Highly Urban/ Urban', 'z_Highly Rural/ Rural']
}

NUMERICAL_DOMAIN = {
    'AGE': (16.0, 81.0),
    'BLUEBOOK': (1500, 69740),
    'CAR_AGE': (0.0, 28.0),
    'CLM_FREQ': (0, 5),
    'HOMEKIDS': (0, 5),
    'HOME_VAL': (0.0, 885282.0),
    'INCOME': (0.0, 367030.0),
    'KIDSDRIV': (0, 4),
    'MVR_PTS': (0, 13),
    'OLDCLAIM': (0, 57037),
    'TARGET_AMT': (0.0, 107586.13616),
    'TIF': (1, 25),
    'TRAVTIME': (5, 142),
    'YOJ': (0.0, 23.0)
}

NUMERICAL_MOMENTUM = {
    'AGE': [44.787890469092765, 8.624911111973798],
    'BLUEBOOK': [15709.899522117388, 8419.734075472197],
    'CAR_AGE': [8.330472118142882, 5.552805000053336],
    'CLM_FREQ': [0.7985540987624066, 1.1584526813796754],
    'HOMEKIDS': [0.7212351427521138, 1.116323290951908],
    'HOME_VAL': [154879.2406300153, 126797.73938704851],
    'INCOME': [61829.833002727064, 46661.238837161196],
    'KIDSDRIV': [0.17105746844749417, 0.5115340938514881],
    'MVR_PTS': [1.6955030020830781, 2.1471117444508745],
    'OLDCLAIM': [4037.0762161499815, 8777.139104437798],
    'TARGET_AMT': [1504.32464812283, 4704.0269297500545],
    'TIF': [5.35130498713393, 4.146635309197826],
    'TRAVTIME': [33.48572478862884, 15.908333411412434],
    'YOJ': [10.497677565385331, 3.9876536677289356]
}


def cleaning(
        dataframe: pd.DataFrame,
        numerical_columns: list[str],
        random_state: int = 1234,
        normalization: Literal["none", "min-max", "mean"] = "mean",
        save: bool = False,
        output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    This function has the role to clean the dataset from all the NaN values and provide a dataframe in a proper format

    :param dataframe:
    :param numerical_columns:
    :param random_state:
    :param normalization: It tells whether the dataset has to be normalized or not following the min max values
    :param save:
    :param output_path:
    :return:
    """
    df: pd.DataFrame = dataframe.copy()

    # Making the BLUEBOOK, income, home_val and oldclaim columns into a number column
    if 'INCOME' not in df.columns:
        raise Exception("Missing INCOME column")
    if 'HOME_VAL' not in df.columns:
        raise Exception("Missing HOME_VAL column")
    if 'OLDCLAIM' not in df.columns:
        raise Exception("Missing OLDCLAIM column")
    if 'BLUEBOOK' not in df.columns:
        raise Exception("Missing BLUEBOOK column")

    for col in ['INCOME', 'HOME_VAL', 'OLDCLAIM', 'BLUEBOOK']:
        if str(df[col].dtype) == "str":
            df[col] = df[col].str.replace('$', '', regex=False).str.replace(',', '', regex=False)
            df[col] = pd.to_numeric(df[col])

    # removing the negative value from the CAR_AGE column
    df["CAR_AGE"] = df["CAR_AGE"].abs()

    n_missing = df.isna().sum()
    missing_cols: list[str] = n_missing[n_missing > 0].index.values.tolist()

    # Filling the gap of those numerical entries that have nan value.
    new_df = mice_input(
        df=df,
        columns=[col for col in numerical_columns if col in missing_cols],
        random_state=random_state,
        max_iter=20
    )

    # Fixing the null values in the JOB  columns
    new_df['JOB'] = new_df['JOB'].fillna(value="Unemployed")

    # sorting the table by numerical and categorical values
    categorical_columns = [col for col in df.columns if col not in numerical_columns]
    categorical_columns.sort()
    numerical_columns.sort()

    # Transforming the categorical variables into number
    for col, values in CATEGORICAL_DICT.items():
        if col in new_df.columns:
            mapping = {var: i for i, var in enumerate(values)}

            new_df[col] = new_df[col].map(mapping)

    # Reordering the columns
    new_df = new_df[numerical_columns + categorical_columns]
    # Scaling the dataset for a more stable training
    match normalization:
        case "none":
            pass
        case "min-max":
            for col in numerical_columns:
                min_value, max_value = NUMERICAL_DOMAIN[col]
                new_df[col] = (new_df[col] - min_value) / (max_value - min_value)
        case "mean":
            for col in numerical_columns:
                new_df[col] = (new_df[col] - NUMERICAL_MOMENTUM[col][0]) / NUMERICAL_MOMENTUM[col][1]
    if save:
        if output_path is None:
            raise ValueError("Invalid output_path. Expected a string.")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        new_df.to_csv(output_path, index=True)

    return new_df
