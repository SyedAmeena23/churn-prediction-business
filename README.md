# Customer Churn Prediction – Business-Driven Machine Learning

## Problem Statement
Customer churn leads to direct revenue loss. The objective of this project is to predict customers who are likely to churn so that proactive retention strategies can be applied.

## Dataset Overview
A synthetically generated dataset was used to simulate realistic customer behavior patterns, including tenure, monthly charges, contract type, and internet service. The target variable indicates whether a customer churned.

## Modeling Approach
The data was preprocessed using one-hot encoding for categorical variables and passed through a machine learning pipeline. Logistic Regression was selected as the primary model due to its interpretability and strong baseline performance. Random Forest was evaluated for comparison.

## Model Comparison
Logistic Regression outperformed Random Forest in terms of recall and ROC-AUC. Although Random Forest was tested to capture non-linear relationships, Logistic Regression was selected as the final model due to better performance and clearer interpretability.

## Key Insights
- Month-to-month contracts significantly increase churn risk
- Customers with shorter tenure are more likely to churn
- Higher monthly charges are associated with increased churn

## Business Recommendation
The model prioritizes recall to minimize false negatives, as failing to identify a potential churner results in permanent revenue loss. Customers with short tenure and month-to-month contracts should be targeted with proactive retention offers.

## Limitations
- The dataset is synthetically generated
- Long-term churn behavior was not modeled
- Segment-level performance requires further analysis
