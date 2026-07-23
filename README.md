# Classification Pipeline

An end-to-end pipeline for

1. Cleaning
2. Exploring
3. Modeling

A binary classification task.

## Table of Contents

- [Environment Setup](#1-environment-setup)
- [Exploratory Data Analysis](#2-exploratory-data-analysis)
- [Data Cleaning](#3-data-cleaning)
- [Correlation Analysis](#4-correlation-analysis)
- [Modeling](#5-modeling)
- [Usage](#6-usage)
- [Project Structure](#7-project-structure)

---

## 1. Environment Setup

The project is managed with [uv](https://docs.astral.sh/uv/pip/environments/). All commands below assume the environment
has been created and activated.

1. **Create** a virtual environment at `.venv`:
   ```bash
   uv venv
   ```
2. **Activate** the environment:
   ```bash
   source .venv/bin/activate
   ```
   To deactivate later:
   ```bash
   deactivate
   ```
3. **Sync** dependencies:
   ```bash
   uv sync
   ```

---

## 2. Exploratory Data Analysis

### 2.1 Column Types

A first pass over the raw data groups columns by pandas dtype:

```python
column_type = {
    "float64": ["AGE", "CAR_AGE", "TARGET_AMT", "YOJ"],
    "str": [
        "BLUEBOOK", "CAR_TYPE", "CAR_USE", "EDUCATION", "HOME_VAL", "INCOME",
        "JOB", "MSTATUS", "OLDCLAIM", "PARENT1", "RED_CAR", "REVOKED",
        "SEX", "URBANICITY",
    ],
    "int64": [
        "CLM_FREQ", "HOMEKIDS", "KIDSDRIV", "MVR_PTS", "TARGET_FLAG",
        "TIF", "TRAVTIME",
    ],
}
```

This raw dtype split is misleading in multiple ways:

1. **`INCOME` and `HOME_VAL`** are stored as `str` only because of a leading `$` — they are actually numeric and need to
   be cast after stripping the symbol. Every other `str` column is genuinely categorical.
2. **`int64` columns aren't automatically numeric** — several are really categorical (or ordinal) despite the dtype.
   Each
   column has to be checked individually and this is the analysis:

| Column        | Unique Values | Min | Max | Description                                      |  True Type  |
|:--------------|:-------------:|:---:|:---:|:-------------------------------------------------|:-----------:|
| `CLM_FREQ`    |       6       |  0  |  5  | Number of claims filed                           |  Numerical  |
| `HOMEKIDS`    |       6       |  0  |  5  | Number of children living at home                |  Numerical  |
| `KIDSDRIV`    |       5       |  0  |  4  | Number of teenage/child drivers on the policy    |  Numerical  |
| `MVR_PTS`     |      13       |  0  | 13  | Motor Vehicle Record points (traffic violations) |  Numerical  |
| `TARGET_FLAG` |       2       |  0  |  1  | Target label — whether a claim was filed         | Categorical |
| `TIF`         |      23       |  1  | 25  | Time In Force — years the policy has been active |  Numerical  |
| `TRAVTIME`    |      97       |  5  | 142 | Commute time                                     |  Numerical  |

Hence, the total number of variables to use:

| Type            | # columns |
|:----------------|:---------:|
| **Numerical**   |    13     |
| **Categorical** |    10     |
| **TOTAL**       |    23     |

Plus `TARGET_FLAG` which is a categorical variable and `TARGET_AMT` which is a numerical variable.

### 2.2 Column distinction

After a careful dissertation of the columns, here is the distinctions:

* Categorical variables:

```
{
 'CAR_TYPE': 6,
 'CAR_USE': 2,
 'EDUCATION': 5,
 'JOB': 9,
 'MSTATUS': 2,
 'PARENT1': 2,
 'RED_CAR': 2,
 'REVOKED': 2,
 'SEX': 2,
 'TARGET_FLAG': 2,
 'URBANICITY': 2
 }
```

* Numerical variables:

  These are the statistics of the **NUMERICAL COLUMNS**, computed **before cleaning**:

```
               AGE      CAR_AGE       HOME_VAL         INCOME     TARGET_AMT          YOJ     CLM_FREQ     HOMEKIDS     KIDSDRIV      MVR_PTS     TRAVTIME
count  8155.000000  7651.000000    7697.000000    7716.000000    8161.000000  7707.000000  8161.000000  8161.000000  8161.000000  8161.000000  8161.000000
mean     44.790313     8.328323  154867.289723   61898.094609    1504.324648    10.499286     0.798554     0.721235     0.171057     1.695503    33.485725
std       8.627589     5.700742  129123.774574   47572.682808    4704.026930     4.092474     1.158453     1.116323     0.511534     2.147112    15.908333
min      16.000000    -3.000000       0.000000       0.000000       0.000000     0.000000     0.000000     0.000000     0.000000     0.000000     5.000000
25%      39.000000     1.000000       0.000000   28097.000000       0.000000     9.000000     0.000000     0.000000     0.000000     0.000000    22.000000
50%      45.000000     8.000000  161160.000000   54028.000000       0.000000    11.000000     0.000000     0.000000     0.000000     1.000000    33.000000
75%      51.000000    12.000000  238724.000000   85986.000000    1036.000000    13.000000     2.000000     1.000000     0.000000     3.000000    44.000000
max      81.000000    28.000000  885282.000000  367030.000000  107586.136160    23.000000     5.000000     5.000000     4.000000    13.000000   142.000000
```

## 3. Data Cleaning

The previous numbers aren't trustworthy yet: the data hasn't been cleaned. A negative `CAR_AGE` (`min = -3`) is a clear
sign of
bad values, and the `count` row shows missing entries across several columns. Before drawing conclusions, the data needs
to be checked for:

1. **Missing values** (e.g. `NaN`)
2. **Mis-entered values** (e.g. a negative car age)

### 3.1 Missing Values

| Column     | # Missing |
|:-----------|:---------:|
| `AGE`      |     6     |
| `YOJ`      |    454    |
| `INCOME`   |    445    |
| `HOME_VAL` |    464    |
| `JOB`      |    526    |
| `CAR_AGE`  |    510    |

Several imputation strategies were considered:

| Method                                              | Pros                               | Cons                                                                                              |
|:----------------------------------------------------|:-----------------------------------|:--------------------------------------------------------------------------------------------------|
| Drop rows                                           | Simple, fast                       | Large loss of training data; can introduce bias; some rows may be missing multiple fields at once |
| Statistical imputation (mean/median/mode)           | Simple, fast                       | Shrinks variance, underestimates standard error, and can distort relationships between variables  |
| Multiple Imputation by Chained Equations (**MICE**) | Most accurate of the options above | Computationally expensive on large datasets                                                       |

**MICE was chosen.** It avoids injecting a fixed, uninformative value, and given the dataset's modest size, the extra
computation is negligible on ordinary hardware. The values that it generates are taken from the training set.

**Exception — `JOB`:** rather than impute this column, its missing values were treated as meaningful. Filtering to rows
with a null `JOB`:

```
df[df["JOB"].isna()]["JOB"].unique()  # possible categories
>>> ['Professional', 'z_Blue Collar', 'Clerical', 'Doctor', 'Lawyer', 'Manager', nan, 'Home Maker', 'Student']
```

```
df[df["JOB"].isna()][["AGE", "YOJ", "INCOME"]].describe()

              AGE         YOJ         INCOME
count  526.000000  526.000000     526.000000
mean    46.543726   11.293215  117333.874671
std      7.989576    2.652351   58469.599213
min     22.000000    0.000000    5822.000000
25%     42.000000   10.000000   73139.500000
50%     47.000000   11.461210  109527.000000
75%     52.000000   13.000000  152172.500000
max     66.000000   19.000000  332339.000000
```

Rows with a missing `JOB` skew toward low/zero **Years on Job**. This points to a plausible explanation: a missing `JOB`
doesn't mean "unrecorded" — it means **unemployed**. It was encoded as its own category rather than imputed.

### 3.2 Mislabeled Values

- **`CAR_AGE`**: only a single negative value (`-3`) exists in the raw data. This is almost certainly a sign error
  rather than a genuine data-quality pattern, so it was flipped to positive.
- **Suffixed labels** (e.g. `z_F` for `SEX`): these prefixes are applied consistently within each column, so they don't
  create ambiguity or hidden duplicate categories. They were left as-is rather than stripped.

### 3.3 Before / After

**Before cleaning:**

```
Column type counts: {'float64': 4, 'str': 14, 'int64': 7}

Missing values:
AGE           6
YOJ         454
INCOME      445
HOME_VAL    464
JOB         526
CAR_AGE     510
```

**After cleaning:**

```
Column type counts: {'float64': 6, 'int64': 9, 'str': 10}

Missing values: none
```

The dataset is now clean and ready for further analysis. Before doing that, here below we list the total number of
categorical
variables:

```
{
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

``` 

Moreover, here are some basic statistics about the numerical variables

```
(Pdb) train_df[NUMERICAL_COLUMNS].describe()
               AGE      BLUEBOOK      CAR_AGE     CLM_FREQ     HOMEKIDS       HOME_VAL  ...      MVR_PTS      OLDCLAIM     TARGET_AMT          TIF     TRAVTIME          YOJ
count  8161.000000   8161.000000  8161.000000  8161.000000  8161.000000    8161.000000  ...  8161.000000   8161.000000    8161.000000  8161.000000  8161.000000  8161.000000
mean     44.787890  15709.899522     8.330472     0.798554     0.721235  154879.240630  ...     1.695503   4037.076216    1504.324648     5.351305    33.485725    10.497678
std       8.624911   8419.734075     5.552805     1.158453     1.116323  126797.739387  ...     2.147112   8777.139104    4704.026930     4.146635    15.908333     3.987654
min      16.000000   1500.000000     0.000000     0.000000     0.000000       0.000000  ...     0.000000      0.000000       0.000000     1.000000     5.000000     0.000000
25%      39.000000   9280.000000     4.000000     0.000000     0.000000       0.000000  ...     0.000000      0.000000       0.000000     1.000000    22.000000     9.000000
50%      45.000000  14440.000000     8.000000     0.000000     0.000000  159195.000000  ...     1.000000      0.000000       0.000000     4.000000    33.000000    11.000000
75%      51.000000  20850.000000    12.000000     2.000000     1.000000  236005.000000  ...     3.000000   4636.000000    1036.000000     7.000000    44.000000    13.000000
max      81.000000  69740.000000    28.000000     5.000000     5.000000  885282.000000  ...    13.000000  57037.000000  107586.136160    25.000000   142.000000    23.000000
```

---

## 4. Correlation Analysis

With a proper cleaned dataset it is possible to do an analysis on the values on it:

1. **Numerical variables** — the correlation matrix (absolute values) shows most pairs are weakly correlated, with a
   handful of exceptions above `0.4`. The strongest relationship is between `HOME_VAL` and `INCOME`, which is expected.
2. **Categorical variables** — the target (`TARGET_FLAG`) is weakly associated with most other categorical features (all
   below `0.3`), with one exception at `0.53`.

Here below, it is possible to observe the correlation matrices associated to those two kind of variables

|                       |                                                                                                        |
|:----------------------|:-------------------------------------------------------------------------------------------------------|
| Numerical variables   | <img src="./out/images/correlation_matrix.png" alt="Numerical pairwise matrix" width="700"/>           |
| Categorical variables | <img src="./out/images/categorical_correlation.png" alt="Categorical correlation matrix" width="700"/> |

**Pairwise distributions** — the grids below visualize the same relationships as scatter/distribution plots. The
diagonal shows each variable's own distribution; off-diagonal cells reflect the correlation values above.

|                                                                                          |                                                                                                 |
|:-----------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|
| <img src="./out/images/correlation_grid.png" alt="Numerical pairwise grid" width="500"/> | <img src="./out/images/grid_with_categorical.png" alt="Categorical pairwise grid" width="500"/> |

---

## 5. Modeling

`test.csv` does not include `TARGET_AMT`, confirming it's reserved for a separate regression task and isn't usable as a
training feature for the classification target. It was dropped from the training set.

### 5.0 Dataset Normalization

For stability and description reasons, it is important to normalise the numericals columns domain.
To do so, there are multiple methods:

* Mean/variance normalization
  $$
  Z=\frac{X-\mathbb{E}[X]}{\sqrt{\mathbb{E}[(X-\mathbb{E}[X])^2]}}
  $$
* log normalization
  $$
  z=\log(x)
  $$
* min/max normalization
  $$
  z(x)=\frac{x-min}{max-min}
  $$

The latter method is the best in terms of normalization because it restricts everything into $[0,1]$.
However, it is heavily influenced by the outliers present in the dataset.
For this reason it is necessary to see al the distribution of the numerical variables.

To do so it is necessary to find if there are outliers in the boxplot.
However, from a simple analysis, it is possible to highlight that the range of the domains is very wide:

```python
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
```

For this reason, in order to have a proper comparison, it is shown the boxplot with a min-max normalization.

<img src="./out/images/boxplot_min_max.png" alt="Boxplot with min-max normalization" width="700"/>

From this images it it possible to see that the columns $2, 7, 8, 10, 11, 13$ have very high tails and the main body is
very squashed (see the rectangular). This informations allows to conclude that the best normalization in this case is
the mean/variance nomralization.

Here below, are shown the values of the mean and standard deviation to use for the mean-variance normalization

```python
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

```

The same discussion cannot be applied to the categorical.

### 5.1 Model Selection Criteria

1. Performs well with a limited amount of data.
2. Well-suited to tabular, mixed-type data.

The idea behind the first comes from the small number of data ~8000 lines whose the 80% is used for training the
parameters while the other 20% is used for validating the model. Hence, a 80/20 split.

### 5.2 Candidates Considered

Here is the list of all the models that will used on this dataset.

| Model                       | Rationale                                                                                                                      |
|:----------------------------|:-------------------------------------------------------------------------------------------------------------------------------|
| **XGBoost / LightGBM**      | Best-in-class for tabular data; handles mixed types and missing values natively                                                |
| **Random Forest**           | Robust non-linear baseline; hard to overfit, minimal tuning required                                                           |
| **Logistic Regression**     | Essential baseline — fast, simple, interpretable                                                                               |
| **Shallow NN (1–2 layers)** | Even shallow architectures need heavier preprocessing (scaling, encoding) and tend to underperform trees on small tabular data |

#### 5.2.1 Logistic Regression

A linear baseline classifier using `lbfgs` (a quasi-Newton solver well suited to smaller/medium datasets and
L2-penalized
problems). `class_weight="balanced"` reweights classes inversely to their frequency, which helps with class imbalance.
Fast, interpretable (coefficients map directly to feature effects), but limited to linear decision boundaries.

#### 5.2.2 Random Forest

An ensemble of decorrelated decision trees trained via bagging. `max_depth=None` lets trees grow until leaves are pure (
or hit min_samples_leaf), which can lead to overfitting on noisy data. `class_weight="balanced"` reweights samples per
class; `n_jobs=-1` parallelizes across all cores.

#### 5.2.3 XGBoost

A gradient-boosted tree ensemble with regularization built in.
`scale_pos_weight` handles class imbalance by upweighting the positive class in the loss.
Generally the strongest performer of the three on structured/tabular data, at the cost of more hyperparameters and less
interpretability.

#### 5.2.4 Neural Network

The neural Network is a 2 layer deep neural network. Firstly it transforms the categorical variables into numerical one
with a one-hot encoding
Here below it is shown the transformation:

```python
dimensions = [2, 2, 2, 5, 9, 2, 6, 2, 2, 2]
embeddings = [round(dimension ** (1 / 4)) for dimension in dimensions]
>> [1, 1, 1, 1, 2, 1, 2, 1, 1, 1]

sum([1, 1, 1, 1, 2, 1, 2, 1, 1, 1])
>> 12
```

The output dimension, `[1, 1, 1, 1, 2, 1, 2, 1, 1, 1]`, is reasonable because the number of categorical variables in
each entry is very low. The result is a numerical input of dimensionality of 25: 12 from the categorical one and 13 from
the numerical.

After that, the numerical and categorical variables are concatenated and the network is defined as follows:

```python
import torch.nn as nn

input_dim = 25
hidden_dims: int = 128
dropout: float = 0.2

nn.Sequential(*[
    nn.Linear(input_dim, hidden_dims),
    nn.BatchNorm1d(hidden_dims),
    nn.LeakyReLU(),
    nn.Dropout(dropout),
    nn.Linear(hidden_dims, 1),
])
```

The rule of thumb here, is to use a total numer of parameters that is the same order of the data.
Since the total number of values to use in the training procedure is ~8000 using an high number of parameters would lead
to the problem of overfitting. Therefore, the hidden dimension that has been used is `512`.

Here the loss of the whole training is shown here

<img src="./out/images/nn_loss.png" alt="Neural network training loss" width="600"/>


Moreover, the final model that is considered is not the model after the last iteration but, since it is used an early
stopping procedure, it is taken into consideration the model that generates the lowest validation error.

### 5.3 Validation Results

Before given the results of the experiments it is possible to provide some **PREDICTIONS**:

1. **XGBoost** is expected to outperform **Random Forest** because the two models build their trees differently: Random
   Forest
   grows trees independently in parallel and averages their predictions, mainly reducing variance, whereas XGBoost grows
   trees sequentially, with each new tree explicitly trained to correct the residual errors of the previous ensemble.
   This targeted, error-driven approach typically allows XGBoost to achieve lower bias and better overall performance on
   structured data, provided it is properly regularized to avoid overfitting.

2. The **neural network** is expected to outperform **logistic regression** because logistic regression is essentially a
   linear layer followed by a sigmoid activation, which restricts it to modeling linearly separable decision boundaries.
   In a neural network, the sigmoid still produces the final probability score in [0,1], but the input to this function
   is computed by one or more hidden layers, which generalize the linear layer and, thanks to their nonlinear
   activations, can approximate a much wider class of functions. This gives the neural network greater representational
   capacity than logistic regression, allowing it to capture nonlinear relationships in the data — though this advantage
   typically holds only with sufficient training data, since the added capacity can lead to overfitting on small or
   already linearly separable datasets.

Here below are given the results of the models on the validation dataset

| Metric    | Logistic | Random Forest | XGBoost | Neural Network |
|:----------|---------:|--------------:|--------:|---------------:|
| Accuracy  |   0.7038 |        0.7907 |  0.7662 |         0.5555 |
| Precision |   0.4624 |        0.5974 |  0.5486 |         0.2719 |
| Recall    |   0.7407 |        0.6389 |  0.6528 |         0.3784 |
| F1 Score  |   0.5694 |        0.6174 |  0.5962 |         0.3164 |

### 5.3.1 Confusion Matrices

From these experiments, it is shown that

**Confusion matrices:**

| Model               |                                                                                                                |
|:--------------------|:---------------------------------------------------------------------------------------------------------------|
| Logistic Regression | <img src="./out/images/logistic_confusion_matrix.png" alt="Logistic regression confusion matrix" width="700"/> |
| Random Forest       | <img src="./out/images/random_forest_confusion_matrix.png" alt="Random forest confusion matrix" width="700"/>  |
| XGBoost             | <img src="./out/images/xgboost_confusion_matrix.png" alt="XGBoost confusion matrix" width="700"/>              |
| Neural Network      | <img src="./out/images/nn_confusion_matrix_train.png" alt="Neural network confusion matrix" width="700"/>      |

**Takeaway:** Random Forest and XGBoost both show clear signs of overfitting the training data — validation performance
drops off relative to training performance for both. Logistic Regression, while the weakest on accuracy/precision,
generalizes more consistently and has the best recall.

---

### 5.4 Further analysis

Are these results satisfying? NO, under lot of point of views:

1. None of the predictions are satisfied
2. "If something is too good then it is wrong": a perfect score is not credible.
3. The threshold for the prediction is hard coded to `0.5`.

What are the possible solution to those problems:

1. In order to have better metrics it is necessary to do a Cross validation because those results could be the result of
   a particular split.
2. It is necessary to find an optimal threshold for each model.

### 5.4.1 Cross validation

Here below, it is shown the cross validation results of the models with a 20-FOLD

| Metric    | Logistic            | Random Forest       | XGBoost             |
|:----------|:--------------------|:--------------------|:--------------------|
| Accuracy  | 0.7125 ± 0.0195     | 0.7793 ± 0.0188     | **0.7714 ± 0.0214** |
| Precision | 0.4712 ± 0.0239     | **0.5831 ± 0.0391** | 0.5618 ± 0.0394     |
| Recall    | **0.7375 ± 0.0572** | 0.5810 ± 0.0448     | 0.6186 ± 0.0482     |
| F1 Score  | 0.5746 ± 0.0329     | 0.5811 ± 0.0355     | **0.5879 ± 0.0365** |

### 5.4.2 ROC CURVE

Up to now all the analys have been done with a fixed threshold of 0.5. However, in this particular case, this is not the
right choice to do because it could be a non optimal threshold.
In order to have an optimal threshold it is necessary to study the roc plot which allows to see the correlation between
the TRUE POSITIVE and the FALSE POSITIVE that the model predicts respect to the threshold that is set, i.e.
$$
ROC(M):=\{(FPR(\epsilon),TPR(\epsilon))|\epsilon\in [0,1]\}
$$
However, the true positive rate could be a false indicator when it comes to unbalanced dataset. For this reason, it is
also used the precision which is not influenced by the unbalancement.

Here below, there is the table of the ROC for the previous tested model with the best threshold taken from the Youden's
statistic, i.e.
$$
J^*:=\arg\max_{\epsilon}TPR(\epsilon)-FPR(\epsilon)
$$

Here are the results of the finetuning of the threshold on a specific model.

| Metric          | logistic | random_forest |  xgboost |       nn |
|:----------------|---------:|--------------:|---------:|---------:|
| auc             | 0.724407 |  **0.848925** | 0.780629 | 0.748153 |
| best_threshold  | 0.787786 |      0.443333 | 0.207764 | 0.721962 |
| sensitivity_tpr | 0.684162 |  **0.826753** | 0.757083 | 0.662796 |
| precision       | 0.411683 |  **0.512968** | 0.453534 | 0.446216 |
| recall          | 0.684162 |  **0.826753** | 0.757083 | 0.662796 |
| f1score         | 0.514046 |  **0.633114** | 0.567252 | 0.533358 |
| accuracy        | 0.658743 |  **0.747212** | 0.695258 | 0.694033 |

<img src="./out/images/roc.png" alt="ROC" width="600"/>

## 6. TEST

The test dataset was given without target, hence it is impossible to check whether the models would perform well or not.
However, it is possible to see if the input in the test set are reasonable with the training data. This is important
because if there is a data drift between the training and the test set then the model could be way worse than what has
been expected.

To provide this information it is performed, for each numerical column after a cleaning procedure, the
Kolmogorov-Smirnov Test for checking if the two distributions are the same, i.e.
$$
\begin{cases}
H_0: F=G\\
H_1: F\ne G
\end{cases}
$$
These are the results for the continuous columns

| column     | p-value               |
|:-----------|:----------------------|
| AGE        | 0.8069909669046417    |
| BLUEBOOK   | 0.1416391660614478    |
| CAR_AGE    | 0.25943330799577596   |
| CLM_FREQ   | 0.8606758943717128    |
| HOMEKIDS   | 0.9998244245635314    |
| HOME_VAL   | 0.7072359476681808    |
| INCOME     | 0.0057653737886946615 |
| KIDSDRIV   | 1.0                   |
| MVR_PTS    | 0.6167875079757198    |
| OLDCLAIM   | 0.7077361637823101    |
| IF         | 0.19273621505348473   |
| RAVTIME    | 0.7077901103201417    |
| OJ         | 0.7583687275755767    |
| CAR_TYPE   | 0.9532081339630717    |
| CAR_USE    | 0.7586069016332871    |
| EDUCATION  | 0.9639526376070472    |
| JOB        | 0.4390249066414849    |
| MSTATUS    | 0.9999999999996769    |
| PARENT1    | 0.9999434200603762    |
| ED_CAR     | 0.9625934820741825    |
| REVOKED    | 1.0                   |
| SEX        | 0.9920820036009839    |
| URBANICITY | 0.7520643917901698    |

> Since almost every column has an high p-value, $>0.005$, there are not enough evidence to reject the null hypothesis
> that the two samples come from the same distribution. This is what most of your columns showed.

The only problem comes from the distribution on the `INCOME` column where the p-value is very close to assess that those
columns have different distribution.

Overall, it is reasonable to assume that the performance of the models do not differ too much from the previous results.

## 7. Usage

Run with `--help` to see all available options:

```bash
python main.py --help
```

```
End-to-end classification pipeline.

options:
   -h, --help            show this help message and exit
  --random_state RANDOM_STATE
                        Random state for setting the seed to provide reproducibility.
  --training_data TRAINING_DATA
                        Path to training CSV file.
  --test_data TEST_DATA
                        Path to test CSV file.
  --out_path OUT_PATH   Path for the output predictions CSV
  --inspect             If true allows to examine the dataset.
  --plot_distribution   If true, plot the distribution of the training data.
  --hidden_dims HIDDEN_DIMS
                        Number of hidden units in the mlp model.
  --batch_size BATCH_SIZE
                        Batch size for training.
  --num_epochs NUM_EPOCHS
                        Number of epochs to train for.
  --lr LR               Learning rate to use.

```

Mainly, the script is composed by two parts:

1. the training part:
    ```commandline
    python main.py  --training_data ~/Desktop/mle_test/train_auto.csv
    ```
   With this all the models are created.
   > It is important to run this command first because, due to the model's size. It wasn't possible to pass any model.
   Hence, If one tries to run the test, there is any model available

2. The testing part
    ```commandline
    python main.py  --test_data ~/Desktop/mle_test/test_auto.csv  
    ```
   Since the test dataset does not have any target column, the only thing that it is possible to do is to print the
   model's output.

The only thing that I can do during the test phase is to plot prediction of each model. Here below there is a plot where
the zeros and ones are shown as stripes in an image


<img src="./out/images/model_predictions.png" width="700"/>

While here below it is shown the iter models agreement

<img src="./out/images/test_predictions.png" width="700"/>
# auto_insurance_classification
