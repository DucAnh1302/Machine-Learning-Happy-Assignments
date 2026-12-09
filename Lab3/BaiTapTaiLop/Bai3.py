# Thư viện
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import numpy as np
# Tải dữ liệu
data = load_diabetes()

df = pd.DataFrame(data.data, columns=data.feature_names)
print(df.head())

X = data.data # Đặc trưng
y = data.target # Nhãn

# chuyển đổi trung thành nhãn phân loại dựa trên giá trị trung bình
median_value = np.median(y)
y = np.where(y > median_value, 1, 0)  # Nhãn

# Chia tập dữ liệu thành tập huấn luyện và tập kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Khởi tạo và huấn luyện mô hình Naïve Bayes
model = GaussianNB()
model.fit(X_train, y_train)

# Dự đoán trên tập kiểm tra
y_pred = model.predict(X_test)

# Đánh giá mô hình
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"Độ chính xác của mô hình: {accuracy*100:.2f}%")
print("Báo cáo phân loại:\n", report)
print("Ma trận nhầm lẫn:\n", conf_matrix)
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")