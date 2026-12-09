# Thư viện
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import MinMaxScaler

from Bai1 import evaluate_model

os.path.abspath(os.path.dirname(__file__))

# Tải dữ liệu
csv_file = Path(__file__).parent / 'dataset' / 'spam.csv'

df = pd.read_csv(csv_file, encoding='latin-1')

print(df.head())

y = df['v1']  # Nhãn
X = df['v2']  # Đặc trưng

# Mã hóa dữ liệu dạng chuỗi thành số
vectorizer = CountVectorizer(stop_words='english')
X = vectorizer.fit_transform(X).toarray()
# Mã hóa nhãn
y = y.map({'ham': 0, 'spam': 1}).values

# Chia tập dữ liệu thành tập huấn luyện và tập kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# đưa về khoảng giá trị [0, 1] để phù hợp với các mô hình Naïve Bayes
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# naive bayes gaussian
model = GaussianNB()
# model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(
    y_test, y_pred,
    target_names=['ham', 'spam'],
    zero_division=0
)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Độ chính xác: {accuracy*100:.2f}%")
print("Báo cáo phân loại:\n", report)
print("Ma trận nhầm lẫn:\n", conf_matrix)
