Multiple Linear Regression (MLR)

<img width="515" height="388" alt="images (3)" src="https://github.com/user-attachments/assets/be0f6248-dbb2-4dc2-8ccc-571210ef54eb" />



📌 Overview

Multiple Linear Regression (MLR) is a statistical and machine learning technique used to model the linear relationship between a single continuous dependent variable (target) and two or more independent variables (features/predictors). It is an extension of Ordinary Least Squares (OLS) simple linear regression.

This repository contains the implementation, theoretical explanation, evaluation metrics, and practical examples of Multiple Linear Regression.
📋 Key Assumptions

For Multiple Linear Regression to produce valid and reliable results, the following assumptions (often remembered via the acronym LINE + Multicollinearity) must hold:

Linearity: There is a linear relationship between the dependent variable and each independent variable.

Independence: Observations are independent of each other (no autocorrelation in residuals).

Normality: The residuals (errors) of the model are normally distributed.

Equal Variance (Homoscedasticity): The variance of residuals is constant across all levels of the independent variables.

No Multicollinearity: Independent variables should not be highly correlated with one another (can be checked using Variance Inflation Factor, or VIF).

 Pros and Cons

✅ Advantages

Simple to implement and computationally efficient.

Highly interpretable coefficients (easy to understand feature impact).

Serves as a strong baseline model for regression tasks.

❌ Limitations

Sensitive to outliers and noisy data.

Assumes a strictly linear relationship between variables.

Prone to overfitting if too many irrelevant features are included (mitigated using Ridge/Lasso regularization).
