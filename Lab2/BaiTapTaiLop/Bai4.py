from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

# 1. Tải dữ liệu
current_dir = Path(__file__).resolve().parent
housing_data_path = current_dir / "Dataset" / "HousingData.csv"

df = pd.read_csv(housing_data_path)

# 2. Tách đặc trưng (X) và nhãn mục tiêu (y)
X = df.drop("MEDV", axis=1)
y = df["MEDV"]

valid_y_mask = y.notna()
X = X[valid_y_mask]
y = y[valid_y_mask]

# 3. Chia tập train / test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Điền giá trị thiếu và chuẩn hóa
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 1. Hồi quy với SVR (dự đoán giá trị liên tục của MEDV)
def ThuatToanSVR():
    c_values = [0.1, 1, 10, 50, 100]
    for c in c_values:
        svr = SVR(kernel="rbf", C=c, gamma="scale")
        svr.fit(X_train, y_train)
        y_pred = svr.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print(f"C={c:<5} | MSE: {mse:.4f} | R^2: {r2:.4f}")


# 2. Phân loại với SVC (chuyển MEDV thành 2 lớp: 1 = Giá cao >= trung vị, 0 = Giá thấp)
def ThuatToanSVC():
    median_price = y_train.median()
    y_train_cls = (y_train >= median_price).astype(int)
    y_test_cls = (y_test >= median_price).astype(int)

    c_values = [0.1, 1, 10, 50, 100]
    for c in c_values:
        svc = SVC(kernel="rbf", C=c, gamma="scale")
        svc.fit(X_train, y_train_cls)
        y_pred = svc.predict(X_test)

        acc = accuracy_score(y_test_cls, y_pred)
        f1 = f1_score(y_test_cls, y_pred)
        print(f"C={c:<5} | Accuracy: {acc:.4f} | F1-score: {f1:.4f}")


if __name__ == "__main__":
    while True:
        try:
            choose = int(input("Chọn thuật toán (1: SVR, 2: SVC, 0: Thoát): "))
            if choose == 1:
                print("Kết quả của thuật toán SVR:")
                ThuatToanSVR()
            elif choose == 2:
                print("Kết quả của thuật toán SVC:")
                ThuatToanSVC()
            elif choose == 0:
                print("Thoát chương trình.")
                break
            else:
                print("Lựa chọn không hợp lệ. Vui lòng chọn lại.")
        except ValueError:
            print("Vui lòng nhập một số nguyên.")