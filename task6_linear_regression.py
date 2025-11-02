# Task 6: Linear Regression demo using sklearn
# Dataset: Boston-like synthetic data using make_regression

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def run():
    X, y = make_regression(n_samples=200, n_features=3, noise=10.0, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    lr = LinearRegression()
    lr.fit(Xtr, ytr)
    preds = lr.predict(Xte)
    print("MSE:", mean_squared_error(yte, preds))
    print("R2 score:", r2_score(yte, preds))
    print("Coefficients:", lr.coef_, "Intercept:", lr.intercept_)

if __name__ == "__main__":
    run()
