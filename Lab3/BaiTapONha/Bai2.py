# Thư viện
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier as decision_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import numpy as np
# Tải dữ liệu
data = load_digits()

df = pd.DataFrame(data.data, columns=data.feature_names)
print(df.head())

X = data.data # Đặc trưng
y = data.target # Nhãn (10 lớp chữ số viết tay từ 0 đến 9)

# Chia tập dữ liệu thành tập huấn luyện và tập kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Đưa về khoảng giá trị [0, 1] (fit trên tập train để tránh rò rỉ dữ liệu)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Hàm đánh giá chung
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=[str(i) for i in range(10)],
        zero_division=0
    )
    conf_matrix = confusion_matrix(y_test, y_pred)

    print(f"Độ chính xác: {accuracy*100:.2f}%")
    print("Báo cáo phân loại:\n", report)
    print("Ma trận nhầm lẫn:\n", conf_matrix)


# Gaussian Naive Bayes
def train_gaussian_nb(X_train, y_train):
    model = GaussianNB()
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test)

# Decision Tree
def train_decision_tree(X_train, y_train):
    model = decision_tree(random_state=42)
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    while True:
        print("Chọn mô hình để huấn luyện:")
        print("1. Gaussian Naïve Bayes")
        print("2. Decision Tree")
        print("0. Thoát")

        choice = input("Nhập lựa chọn của bạn (1-0): ")

        if choice == '1':
            train_gaussian_nb(X_train, y_train)
        elif choice == '2':
            train_decision_tree(X_train, y_train)
        elif choice == '0':
            print("Thoát chương trình.")
            break
        else:
            print("Lựa chọn không hợp lệ. Vui lòng thử lại.")