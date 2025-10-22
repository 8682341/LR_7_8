import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Генерація даних (варіант 5)
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.4 * X**2 + X + 4 + np.random.randn(m, 1)

# 2. Поділ на train/test
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Функція для побудови кривих навчання
def plot_learning_curves(model, X_train, y_train, X_val, y_val, title):
    train_errors, val_errors = [], []
    for m in range(2, len(X_train)):
        model.fit(X_train[:m], y_train[:m])
        y_train_predict = model.predict(X_train[:m])
        y_val_predict = model.predict(X_val)
        train_errors.append(mean_squared_error(y_train[:m], y_train_predict))
        val_errors.append(mean_squared_error(y_val, y_val_predict))
    plt.plot(np.sqrt(train_errors), "r-+", linewidth=2, label="train")
    plt.plot(np.sqrt(val_errors), "b-", linewidth=2, label="val")
    plt.legend()
    plt.title(title)
    plt.xlabel("Кількість тренувальних зразків")
    plt.ylabel("RMSE")
    plt.grid(True)
    plt.show()

# 4. Лінійна модель
lin_reg = LinearRegression()
plot_learning_curves(lin_reg, X_train, y_train, X_val, y_val, "Криві навчання — Лінійна регресія")

# 5. Поліном 2-го ступеня
poly2 = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly2 = poly2.fit_transform(X_train)
X_val_poly2 = poly2.transform(X_val)
poly_reg2 = LinearRegression()
plot_learning_curves(poly_reg2, X_train_poly2, y_train, X_val_poly2, y_val, "Криві навчання — Поліном 2-го ступеня")

# 6. Поліном 10-го ступеня
poly10 = PolynomialFeatures(degree=10, include_bias=False)
X_train_poly10 = poly10.fit_transform(X_train)
X_val_poly10 = poly10.transform(X_val)
poly_reg10 = LinearRegression()
plot_learning_curves(poly_reg10, X_train_poly10, y_train, X_val_poly10, y_val, "Криві навчання — Поліном 10-го ступеня")