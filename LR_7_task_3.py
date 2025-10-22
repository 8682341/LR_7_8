import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.preprocessing import PolynomialFeatures

# 1. Завантаження даних
input_file = 'data_multivar_regr.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# 2. Розбиття на train/test
num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

# 3. Лінійна регресія
linear_regressor = linear_model.LinearRegression()
linear_regressor.fit(X_train, y_train)
y_pred_linear = linear_regressor.predict(X_test)

# 4. Метрики лінійної моделі
print("Linear Regression Performance:")
print("MAE =", round(sm.mean_absolute_error(y_test, y_pred_linear), 3))
print("MSE =", round(sm.mean_squared_error(y_test, y_pred_linear), 3))
print("R2 =", round(sm.r2_score(y_test, y_pred_linear), 3))

# 5. Поліноміальна регресія (ступінь 10)
polynomial = PolynomialFeatures(degree=10)
X_train_poly = polynomial.fit_transform(X_train)
X_test_poly = polynomial.fit_transform(X_test)

poly_model = linear_model.LinearRegression()
poly_model.fit(X_train_poly, y_train)
y_pred_poly = poly_model.predict(X_test_poly)

# 6. Метрики поліноміальної моделі
print("\nPolynomial Regression (degree=10) Performance:")
print("MAE =", round(sm.mean_absolute_error(y_test, y_pred_poly), 3))
print("MSE =", round(sm.mean_squared_error(y_test, y_pred_poly), 3))
print("R2 =", round(sm.r2_score(y_test, y_pred_poly), 3))

# 7. Тестова точка (згідно методички)
datapoint = [[7.75, 6.35, 5.56]]
poly_datapoint = polynomial.fit_transform(datapoint)

print("\nPrediction for datapoint", datapoint)
print("Linear regression:", linear_regressor.predict(datapoint))
print("Polynomial regression:", poly_model.predict(poly_datapoint))