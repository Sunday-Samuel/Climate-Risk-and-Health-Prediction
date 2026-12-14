# Incubator Hub Data Science and Machine Learning
## Climate Risk and Health Prediction

A machine learning project that predicts whether a recorded death in Uganda is climate-sensitive, based on demographic records, location, date of death, and daily weather observations.

Built as a capstone project for the Incubator Hub Data Science and Machine Learning programme.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset Summary](#dataset-summary)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering and Preprocessing](#feature-engineering-and-preprocessing)
- [Modelling and Results](#modelling-and-results)
- [Feature Importance and Key Findings](#feature-importance-and-key-findings)
- [Limitations and Future Work](#limitations-and-future-work)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)

---

## Project Overview

Extreme weather, shifting rainfall patterns, and temperature fluctuations increase the burden of climate-sensitive illnesses such as malaria, diarrhoeal disease, and respiratory infections. Reliable risk predictions can help public health officers identify the demographic groups most vulnerable to climate-related mortality and plan medical supplies, community outreach, and early alerts more effectively.

- **Task:** Binary classification
- **Target variable:** `is_climate_sensitive`
  - `1` = Climate-sensitive death (**65.1%** of training records)
  - `0` = Not climate-sensitive (**34.9%** of training records)

---

## Dataset Summary

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `Train (1).csv` | 3,146 | 13 | Labelled mortality records (October 2007 to December 2022) |
| `Test.csv` | 1,030 | 12 | Unlabelled test records used to generate `Submission.csv` |

Data quality checks confirmed **0 missing values** and **0 duplicate rows** across both files.

### Column Reference (`data_dictionary.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `ID` | String | Unique identifier for each mortality record |
| `zone` | Categorical | Settlement type (`Rural` or `Peri_urban`) |
| `gender` | Categorical | Gender of the individual (`Male` or `Female`) |
| `deathdate` | Date (`YYYY-MM-DD`) | Recorded date of death |
| `age` | Float | Age at time of death in years (`0` to `110`, median `3.0`) |
| `avg_temperature` | Float | Daily average temperature at the record date (`18.9°C` to `27.0°C`) |
| `max_temperature` | Float | Daily maximum temperature (`20.9°C` to `34.1°C`) |
| `min_temperature` | Float | Daily minimum temperature (`15.0°C` to `21.8°C`) |
| `precipitation` | Float | Daily total precipitation (`0.0` to `16.6` mm) |
| `latitude` | Float | Latitude coordinate of the community |
| `longitude` | Float | Longitude coordinate of the community |
| `location` | String | Village, town, or district name in Uganda |
| `is_climate_sensitive` | Integer (`0`/`1`) | Target variable (present in `Train (1).csv` only) |

---

## Exploratory Data Analysis

Key patterns observed during exploration:

- **Strong age gradient:** Mortality records are heavily skewed toward young children (at least 25% of records are infants aged `0`, and half are aged `3` or younger). Roughly **83%** of deaths under age 5 are climate-sensitive, falling steadily to **29%** among adults over age 60 (`-0.44` correlation with the target).
- **Gender and zone:** Female records have a slightly higher climate-sensitive share (**67%**) than male records (**63%**). Rural (**66%**) and peri-urban (**64%**) zones have nearly identical overall rates on their own.
- **Daily weather overlap:** Both outcome groups share an average daily temperature near **22.1°C** with similar spread, showing that single-day temperature or rainfall alone does not cleanly separate the two classes.
- **Geographic clustering:** Most training records cluster in eastern Uganda (around Iganga and neighbouring districts), with climate-sensitive and non-climate-sensitive cases occurring side by side in the same communities.

---

## Feature Engineering and Preprocessing

### Engineered Features

Five domain features were derived from the raw columns prior to modelling:

| Feature | Source | Rationale |
|---------|--------|-----------|
| `death_month` | `deathdate` | Captures month-to-month seasonal variation (`1` to `12`) |
| `death_year` | `deathdate` | Captures multi-year shifts in climate-sensitive mortality (`2007` to `2022`) |
| `season` | `death_month` | Flags Uganda's main rainy months (`Mar-May` and `Sep-Nov` as `Wet`, others `Dry`) |
| `age_group` | `age` | Groups age into four life stages: `Under 5`, `6 to 18`, `19 to 60`, and `Over 60` |
| `temp_range` | `max_temperature - min_temperature` | Measures within-day temperature swing when daily averages overlap |

### Preprocessing Steps

1. **Categorical encoding:** One-hot encoded `zone`, `gender`, `season`, and `age_group` (`drop_first=True`) and aligned training and test columns.
2. **Validation split:** Held out **20%** of `Train (1).csv` (630 rows) as a stratified validation set (`random_state=42`) so class proportions match the 80% training split (2,516 rows).
3. **Feature scaling:** Standardised all numeric columns (`StandardScaler` fitted strictly on the training split and applied to validation and test sets) so linear models converge reliably without data leakage.

---

## Modelling and Results

Three model families with different strengths were trained and compared on the held-out validation set, followed by hyperparameter tuning and soft-voting ensembling:

1. **Logistic Regression:** Fast, interpretable linear baseline modelling log-odds of climate sensitivity.
2. **Random Forest:** Bagged ensemble of 200 depth-limited trees (`max_depth=8`, `min_samples_leaf=5`) to capture feature interactions without memorising noisy daily weather values.
3. **Gradient Boosting (`HistGradientBoostingClassifier`):** Shallow sequential trees (`max_depth=3`, `min_samples_leaf=30`) tuned via 5-fold cross-validation (`GridSearchCV` scoring on `ROC-AUC`, best `learning_rate=0.03`).
4. **Soft-Voting Ensemble (Final Model):** Weighted probability average (`[2, 1, 2]`) combining Logistic Regression, Random Forest, and tuned Gradient Boosting.

### Validation Performance

| Model | Accuracy | Macro F1 | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | 0.7651 | 0.7244 | 0.8348 |
| Random Forest | 0.7524 | 0.7095 | 0.8317 |
| Gradient Boosting | 0.7635 | 0.7237 | 0.8379 |
| **Soft-Voting Ensemble (Final)** | **0.7714** | **0.7303** | **0.8420** |

*(Constraining tree depth improved Random Forest ROC-AUC from `0.811` to `0.832` and Gradient Boosting ROC-AUC from `0.812` to `0.838`, while combining all three models achieved the best score on every metric.)*

---

## Feature Importance and Key Findings

Permutation importance on the validation set (`ROC-AUC` drop across 10 shuffles) highlights what drives the final ensemble:

| Rank | Feature | Mean ROC-AUC Drop | Interpretation |
|------|---------|-------------------|----------------|
| 1 | `age` | `0.1672` | Primary predictor; young children face the highest climate-sensitive risk |
| 2 | `death_year` | `0.0857` | Captures strong year-over-year shifts in recorded climate-sensitive share |
| 3 | `age_group_Over 60` | `0.0236` | Reinforces lower climate-sensitive share among older adults |
| 4 | `age_group_19 to 60` | `0.0066` | Separates working-age adults from paediatric cases |
| 5 | `gender_Male` | `0.0029` | Reflects lower climate-sensitive share among male deaths |
| 6 | `age_group_6 to 18` | `0.0017` | Distinguishes school-age children from under-5s |
| 7 | `temp_range` | `0.0014` | Daily temperature swing contributes more than daily mean temperature |

---

## Limitations and Future Work

- **Error rate:** At **77.1%** validation accuracy, roughly 1 in 4 cases is still misclassified because demographic and same-day weather variables do not capture individual clinical history or household living conditions.
- **Lagged weather exposure:** Diseases such as malaria and waterborne infections typically lag rainfall and temperature shifts by 1 to 12 weeks. Integrating the multi-week satellite features documented in `downloaded_climate_features_data_dictionary.csv` (7-, 30-, and 90-day CHIRPS rainfall, ERA5-Land temperature, MODIS vegetation index, and SRTM elevation/slope) is the most promising next step.
- **Assumed rainy calendar:** The `season` flag uses typical Ugandan wet months rather than measured cumulative rainfall anomalies.
- **Geographic transferability:** Because records are concentrated in specific surveyed communities, performance in newly surveyed regions should be validated with location-grouped cross-validation before wider deployment.

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

### Installation and Execution

1. Clone the repository:
   ```bash
   git clone https://github.com/Latimax/Climate-Risk-and-Health-Prediction.git
   cd Climate-Risk-and-Health-Prediction
   ```
2. Install the required packages:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```
3. Open `Climate-Risk-and-Health-Prediction.ipynb` in Jupyter Notebook, JupyterLab, or VS Code and run all cells from top to bottom. The final section trains the ensemble on the full training dataset and outputs `Submission.csv` (1,030 rows).

---

## Repository Structure

```text
.
├── Climate-Risk-and-Health-Prediction.ipynb         # Full EDA, feature engineering, and modelling notebook
├── Project Description.docx                         # Capstone project brief and deliverables
├── data_dictionary.csv                              # Descriptions of the 13 columns in the main dataset
├── downloaded_climate_features_data_dictionary.csv  # Reference dictionary for lagged satellite climate features
├── Train (1).csv                                    # Training dataset (3,146 labelled records)
├── Test.csv                                         # Test dataset (1,030 unlabelled records)
├── Submission.csv                                   # Final ensemble predictions for Test.csv
└── README.md                                        # Project documentation
```
