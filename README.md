# Bank Marketing Campaign Prediction

In this project, I try to predict whether a bank customer will subscribe to a term deposit.

## Questions I wanted to answer
- Which details are linked with subscribing?
- Can customers be grouped using clustering?
- Can I predict subscription before calling the customer?
- What changes if I know the call duration?

## Data
I used the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bankmarketing) from a Portuguese bank. It has 45,211 records and 17 columns. Only 11.7% of customers subscribed, so the data is imbalanced.

## What I did
1. Checked the data and explored it with charts
2. Used the Mann-Whitney U test on account balance
3. Grouped a sample of 12,000 customers into 4 clusters with MiniBatch K-Means
4. Compared Logistic Regression, Decision Tree, Random Forest and Extra Trees
5. Picked Random Forest by F1-score, then tuned it

## Charts
![Subscription distribution](images/subscription_distribution.png)
![Subscription rate by job](images/subscription_by_job.png)
![Subscription rate by month](images/subscription_by_month.png)

## Balance test
The median balance was 733 for subscribers and 417 for others. The difference was statistically significant (p < 0.05).

## Results
| Metric | Before the call | After the call |
|---|---|---|
| Accuracy | 85.14% | 86.35% |
| Precision | 40.43% | 45.44% |
| Recall | 57.09% | 82.89% |
| F1-score | 47.34% | 58.70% |
| ROC-AUC | 0.799 | 0.927 |

The "before the call" model is the tuned one. The "after the call" model also uses call duration and was not tuned.

## What I noticed
- Call duration improves the results a lot, but it is only known after the call.
- Always predicting "no" would give 88.3% accuracy, so accuracy alone is not enough here.
- The before-call model finds about 57% of subscribers.

## Limitations
The data is old and from one bank, so the results may not apply elsewhere. I used a random train/test split, not one based on time.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Bank-Marketing-Campaign-Prediction.ipynb
```

## Dataset citation
Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

**Mehnaz Yeasmin**
