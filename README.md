# Bank Marketing Campaign Prediction

### Customer Subscription Analysis, Segmentation and Predictive Modelling

## Project Overview

This project focuses on analysing the UCI Bank Marketing dataset and developing machine learning models to predict whether a customer will subscribe to a term deposit.

Bank marketing campaigns involve contacting customers to promote financial products. Analysing customer characteristics and campaign information can help identify patterns associated with subscription behaviour.

The project uses Python for data analysis, statistical testing, customer segmentation and predictive modelling.

## Research Questions

1. Which customer and campaign characteristics are associated with subscription?
2. Can customer groups be explored using unsupervised clustering?
3. How well can subscription be predicted before a call?
4. How do prediction results change when call duration is available after a call?

## Dataset

**Dataset:** Bank Marketing Dataset  
**Source:** UCI Machine Learning Repository

The dataset contains information about direct marketing campaigns conducted by a Portuguese banking institution.

| Description | Details |
|---|---|
| Total records | 45,211 |
| Total columns | 17 |
| Input features | 16 |
| Target variable | y |
| Target classes | Yes / No |
| Problem type | Binary Classification |

The target variable `y` indicates whether a customer subscribed to a term deposit.

### Dataset Distribution

- No subscription: 39,922 (88.3%)
- Subscription: 5,289 (11.7%)

The dataset contains no missing values or duplicate rows according to the notebook's initial data checks. The category `unknown` is retained as a categorical value.

**Dataset source:** https://archive.ics.uci.edu/dataset/222/bankmarketing

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn

## Project Workflow

### 1. Data Loading and Understanding

- Loaded the Bank Marketing dataset.
- Examined dataset dimensions and data types.
- Checked missing values and duplicate records.
- Analysed the target variable distribution.
- Explored numerical and categorical features.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand customer characteristics and subscription patterns.

The analysis includes:

- Customer age distribution.
- Account balance distribution.
- Call duration distribution.
- Subscription rates by occupation.
- Subscription rates by contact month.
- Correlation analysis among numerical variables.

Visualisations were created using Matplotlib and Seaborn.

### 3. Statistical Hypothesis Testing

Applied the Mann–Whitney U test to examine whether account balance distributions differ between customers who subscribed and those who did not.

**Hypotheses:**

- H0: Account balance distributions are the same for both groups.
- H1: Account balance distributions differ between the two groups.

**Results:**

| Measurement | Result |
|---|---:|
| Mann–Whitney U statistic | 124,589,984 |
| p-value | 6.59385 × 10⁻¹⁰¹ |
| Median balance (subscribed) | 733 |
| Median balance (not subscribed) | 417 |

At a significance level of 0.05, the null hypothesis is rejected. The results indicate a statistically significant difference between the two account balance distributions.

### 4. Customer Segmentation Using K-Means

Applied MiniBatch K-Means clustering to explore customer groups.

The clustering process includes:

- Numerical feature scaling.
- Categorical feature encoding.
- Feature preprocessing.
- Sampling 12,000 customer records.
- Creating four customer clusters.
- Analysing cluster characteristics.

The target variable was excluded from the clustering process.

### 5. Machine Learning Models

Developed classification models to predict whether a customer would subscribe to a term deposit.

The following algorithms were explored:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees

Scikit-learn pipelines and ColumnTransformer were used for preprocessing.

### 6. Pre-call Prediction

The first experiment excludes the `duration` feature because call duration is not available before contacting a customer.

This experiment focuses on predicting subscription likelihood using information available before a marketing call.

The initial model comparison selected Random Forest based on F1-score.

**Pre-call model comparison:**

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.8450 | 0.3917 | 0.5879 | 0.4701 | 0.8026 | 0.4527 |
| Extra Trees | 0.8095 | 0.3299 | 0.6096 | 0.4281 | 0.7929 | 0.4287 |
| Decision Tree | 0.8220 | 0.3421 | 0.5652 | 0.4262 | 0.7650 | 0.4015 |
| Logistic Regression | 0.7556 | 0.2672 | 0.6248 | 0.3743 | 0.7723 | 0.4095 |

### 7. Cross-validation and Hyperparameter Tuning

Performed stratified 5-fold cross-validation for the selected initial pre-call model.

RandomizedSearchCV was used to tune the Random Forest classifier.

The best hyperparameters obtained were:

- Number of estimators: 250
- Maximum depth: 12
- Minimum samples per leaf: 10
- Maximum features: 0.7

**Tuned Random Forest results:**

| Metric | Score |
|---|---:|
| Accuracy | 0.8514 |
| Precision | 0.4043 |
| Recall | 0.5709 |
| F1-score | 0.4734 |
| ROC-AUC | 0.7988 |
| PR-AUC | 0.4564 |

### 8. Post-call Prediction

A second experiment includes the `duration` feature.

Unlike the pre-call experiment, this model uses call duration, which is available only after the marketing call has taken place.

The Random Forest classifier achieved the following results:

| Metric | Score |
|---|---:|
| Accuracy | 0.8635 |
| Precision | 0.4544 |
| Recall | 0.8289 |
| F1-score | 0.5870 |
| ROC-AUC | 0.9269 |
| PR-AUC | 0.6119 |

### 9. Comparison of Pre-call and Post-call Models

| Metric | Pre-call | Post-call |
|---|---:|---:|
| Accuracy | 0.8514 | 0.8635 |
| Precision | 0.4043 | 0.4544 |
| Recall | 0.5709 | 0.8289 |
| F1-score | 0.4734 | 0.5870 |
| ROC-AUC | 0.7988 | 0.9269 |
| PR-AUC | 0.4564 | 0.6119 |

The post-call model achieves higher scores across the reported metrics. This is expected because it includes call duration, which provides information unavailable before a call.

The two experiments represent different prediction scenarios.

## Key Findings

- The dataset contains 45,211 customer records.
- Approximately 11.7% of customers subscribed to a term deposit.
- Account balance distributions differ significantly between subscribers and non-subscribers.
- K-Means clustering identified four exploratory customer groups.
- Random Forest achieved the highest F1-score in the initial pre-call model comparison.
- Including call duration increased the observed predictive performance in the post-call experiment.

## Limitations

- The dataset represents historical marketing campaigns from a specific Portuguese bank.
- The findings may not generalise to other financial institutions or current campaigns.
- The dataset is observational, so associations do not establish causation.
- The train/test split is random rather than chronological.
- Classification thresholds may need to reflect business costs and campaign capacity.
- Customer targeting should consider fairness, privacy and regulatory compliance.

## Project Files

```text
Bank-Marketing-Campaign-Prediction/
│
├── BankMarketing.ipynb
├── README.md
└── dataset/
    └── bank-full.csv
```

## How to Run the Project

1. Clone or download this repository.
2. Install Python and Jupyter Notebook.
3. Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn jupyter
```

4. Download the Bank Marketing dataset from the UCI Machine Learning Repository.
5. Update the dataset path in the notebook to match your local file location.
6. Open `BankMarketing.ipynb` in Jupyter Notebook.
7. Run the notebook cells sequentially.

## Author

**Mehnaz Yeasmin**

Data Analytics | Business Analytics | Machine Learning

## Dataset Citation

Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository.

https://doi.org/10.24432/C5K306

---

*This project was developed for educational purposes to explore data analytics, statistical analysis, customer segmentation and machine learning applications in banking marketing campaigns.*
