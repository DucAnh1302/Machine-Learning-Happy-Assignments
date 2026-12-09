from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

# 1. Tải dữ liệu
current_dir = Path(__file__).resolve().parent
housing_data_path = current_dir / "Dataset" / "HousingData.csv"

df = pd.read_csv(housing_data_path)
print(df.head())

# 2. Tách đặc trưng (X) và nhãn mục tiêu (y)
X = df.drop("MEDV", axis=1)
y = df["MEDV"]

# Loại bỏ các dòng bị thiếu nhãn mục tiêu y (nếu có)
valid_y_mask = y.notna()
X = X[valid_y_mask]
y = y[valid_y_mask]

# 3. Chia tập huấn luyện và tập kiểm tra (80% train / 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Điền giá trị thiếu (fit trên train để tránh data leakage) và chuẩn hóa
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Huấn luyện và đánh giá KNN Regressor với các giá trị K
k_values = [3, 5, 7, 9, 11]
for k in k_values:
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    # mse là Mean Squared Error có nghĩa là sai số bình phương trung bình, r2 là hệ số xác định R^2
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"K={k:2d} | MSE: {mse:.4f} | R^2: {r2:.4f}")