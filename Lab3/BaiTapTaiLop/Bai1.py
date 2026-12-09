# Thư viện
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import pandas as pd

os.path.abspath(os.path.dirname(__file__))

# Tải dữ liệu
csv_file = Path(__file__).parent / 'dataset' / 'bank-additional-full.csv'

df = pd.read_csv(csv_file, sep=';')

print(df.head())

y = df['y']  # Nhãn
X = df.drop('y', axis=1)  # Đặc trưng

# Mã hóa dữ liệu dạng chuỗi thành số
for col in X.select_dtypes(include=['object','str']).columns:
    encoder = LabelEncoder()
    X[col] = encoder.fit_transform(X[col])

# Mã hóa nhãn
y = LabelEncoder().fit_transform(y)

# Chia tập dữ liệu thành tập huấn luyện và tập kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# đưa về khoảng giá trị [0, 1] để phù hợp với các mô hình Naïve Bayes
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Hàm đánh giá chung
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=['no', 'yes'],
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


# Multinomial Naive Bayes
def train_multinomial_nb(X_train, y_train):
    model = MultinomialNB()
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test)


# Bernoulli Naive Bayes
def train_bernoulli_nb(X_train, y_train):
    model = BernoulliNB(binarize=0.0)
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    while True:
        print("Chọn mô hình Naïve Bayes để huấn luyện:")
        print("1. Gaussian Naïve Bayes")
        print("2. Multinomial Naïve Bayes")
        print("3. Bernoulli Naïve Bayes")
        print("0. Thoát")

        choice = input("Nhập lựa chọn của bạn (1-0): ")

        if choice == '1':
            train_gaussian_nb(X_train, y_train)
        elif choice == '2':
            train_multinomial_nb(X_train, y_train)
        elif choice == '3':
            train_bernoulli_nb(X_train, y_train)
        elif choice == '0':
            print("Thoát chương trình.")
            break
        else:
            print("Lựa chọn không hợp lệ. Vui lòng thử lại.")