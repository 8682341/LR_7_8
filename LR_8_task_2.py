import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# генерація даних (варіант 5)
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.4 * X**2 + X + 4 + np.random.randn(m, 1)

# лінійна регресія
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)

# поліноміальна регресія (2-го ступеня)
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)

# сортування для коректної побудови ліній
idx = np.argsort(X[:, 0])             # 1D індекси
X_sorted = X[idx, 0]
y_lin_sorted = y_pred_lin[idx].ravel()
y_poly_sorted = y_pred_poly[idx].ravel()

# графік
plt.scatter(X, y, label='дані', s=20)
plt.plot(X_sorted, y_lin_sorted, label='лінійна модель')
plt.plot(X_sorted, y_poly_sorted, label='поліноміальна (2)')
plt.legend()
plt.title('Linear vs Polynomial Regression (variant 5)')
plt.show()

# метрики (перетворюємо в 1D для r2 та ін.)
y_true = y.ravel()
print("Лінійна модель:")
print("MAE =", round(mean_absolute_error(y_true, y_pred_lin.ravel()), 3))
print("MSE =", round(mean_squared_error(y_true, y_pred_lin.ravel()), 3))
print("R2  =", round(r2_score(y_true, y_pred_lin.ravel()), 3))

print("\nПоліноміальна модель:")
print("MAE =", round(mean_absolute_error(y_true, y_pred_poly.ravel()), 3))
print("MSE =", round(mean_squared_error(y_true, y_pred_poly.ravel()), 3))
print("R2  =", round(r2_score(y_true, y_pred_poly.ravel()), 3))

# коефіцієнти поліноміальної моделі
print("\nintercept =", poly_reg.intercept_)
print("coef =", poly_reg.coef_)