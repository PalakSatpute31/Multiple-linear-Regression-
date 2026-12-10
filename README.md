# Multiple-linear-Regression-
Multiple Linear Regression: Concept, Math & ImplementationA structured guide and reference repository covering Multiple Linear Regression—extending linear modeling to predict continuous outcomes from multiple input features.📌 OverviewMultiple Linear Regression (MLR) is a supervised machine learning and statistical method that models the linear relationship between two or more input features (independent variables) and a single continuous output variable (dependent variable).While simple linear regression fits a 2D line, multiple linear regression fits a flat plane (with two predictors) or a hyperplane (with three or more predictors) across multidimensional data.💡 Real-World Use CasesReal Estate Valuation: Predicting house prices using square footage, number of bedrooms, age of the home, and distance to transit.Marketing Analytics: Estimating total sales revenue based on TV, social media, and search engine ad spend.Healthcare & Biology: Predicting patient recovery time or blood pressure based on age, BMI, exercise frequency, and dosage.🧮 Mathematical FormulationFor $n$ input features ($x_1, x_2, \dots, x_n$), the prediction equation is expressed as:$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$$\hat{y}$ (Predicted Target): The estimated continuous output value.$x_1, x_2, \dots, x_n$ (Independent Variables): The input features or predictors.$\beta_0$ (Intercept / Bias): The baseline predicted value of $y$ when all input features equal $0$.$\beta_1, \beta_2, \dots, \beta_n$ (Partial Regression Coefficients): Each $\beta_j$ represents the expected change in $\hat{y}$ for a one-unit increase in $x_j$, holding all other predictors constant (ceteris paribus).Matrix FormFor datasets with $m$ observations and $n$ features, the equation is commonly written in compact matrix notation:$$\hat{\mathbf{y}} = \mathbf{X}\boldsymbol{\beta}$$🎯 Fitting the Model: Ordinary Least Squares (OLS)Just like simple linear regression, MLR measures prediction errors using residuals:$$e_i = y_i - \hat{y}_i$$The model finds the optimal set of weights ($\beta_0, \beta_1, \dots, \beta_n$) by minimizing the Residual Sum of Squares (RSS):$$\text{RSS} = \sum_{i=1}^{m} (y_i - \hat{y}_i)^2$$In closed-form linear algebra, the exact OLS solution is computed via the Normal Equation:$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$⚖️ Simple vs. Multiple Linear RegressionAspectSimple Linear RegressionMultiple Linear RegressionNumber of Predictors1 feature ($x$)2 or more features ($x_1, x_2, \dots, x_n$)Geometric ShapeStraight line in 2DPlane in 3D; hyperplane in higher dimensionsCoefficient MeaningChange in $\hat{y}$ per unit change in $x$Change in $\hat{y}$ per unit change in $x_j$, holding other features fixedFeature InteractionNo predictor-to-predictor overlapMust monitor for multicollinearity and redundant features🐍 Python Implementation (scikit-learn)import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Sample dataset: [Square Footage, Number of Bedrooms]
X = np.array([
    [1200, 2],
    [1500, 3],
    [1800, 3],
    [2200, 4],
    [2500, 4]
])

# Target: House Price (in $1000s)
y = np.array([210, 265, 300, 365, 410])

# Initialize and train the model
model = LinearRegression()
model.fit(X, y)

# Predict price for a 2000 sq. ft. house with 3 bedrooms
sample_house = np.array([[2000, 3]])
predicted_price = model.predict(sample_house)

print(f"Intercept (β0): {model.intercept_:.2f}")
print(f"Coefficients (β1, β2): {model.coef_}")
print(f"Predicted Price: ${predicted_price[0]:.2f}k")
print(f"R² Score: {r2_score(y, model.predict(X)):.4f}")
⚠️ Key Assumptions & Practical ChallengesLinearity: The target variable has a linear relationship with each predictor.No Multicollinearity: Independent variables should not be highly correlated with one another (e.g., including both area in sq. ft. and sq. meters). High multicollinearity makes individual coefficients unstable and hard to interpret.Homoscedasticity: The variance of residuals remains roughly constant across all predicted values.Independence of Errors: Residuals are uncorrelated with each other.Overfitting & Feature Selection: Adding irrelevant features artificially inflates $R^2$. Use Adjusted $R^2$, cross-validation, or regularization techniques (Ridge / Lasso) to maintain generalization.📁 Suggested Repository Structuremultiple-linear-regression/
├── data/
│   └── dataset.csv
├── notebooks/
│   └── multiple_linear_regression.ipynb
├── src/
│   └── train.py
├── requirements.txt
└── README.md
