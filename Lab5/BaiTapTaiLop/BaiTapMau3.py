# Bài tập mẫu 3: Giảm chiều dữ liệu bằng LDA kết hợp Logistic Regression trên tập Iris
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Tải tập dữ liệu Iris
data = load_iris()
X = data.data
y = data.target
target_names = data.target_names

# 2. Chia dữ liệu 70% train / 30% test trước khi fit scaler và LDA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Áp dụng LDA giảm xuống 2 chiều (fit trên tập train kèm nhãn y_train)
lda = LDA(n_components=2)
X_train_lda = lda.fit_transform(X_train_scaled, y_train)
X_test_lda = lda.transform(X_test_scaled)

evr = lda.explained_variance_ratio_
print(f"Tỷ lệ phương sai phân biệt mỗi thành phần: LD1 = {evr[0] * 100:.2f}%, LD2 = {evr[1] * 100:.2f}%")
print(f"Tổng tỷ lệ phương sai phân biệt giữ lại: {evr.sum() * 100:.2f}%")

# 4. Huấn luyện mô hình Logistic Regression trên không gian LDA
model = LogisticRegression(random_state=42)
model.fit(X_train_lda, y_train)
y_pred = model.predict(X_test_lda)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nĐộ chính xác của Logistic Regression sau khi giảm chiều bằng LDA: {accuracy * 100:.2f}%")
print("Ma trận nhầm lẫn:")
print(confusion_matrix(y_test, y_pred))
print("\nBáo cáo phân loại:")
print(classification_report(y_test, y_pred, target_names=target_names))

# 5. Trực quan hóa toàn bộ dữ liệu chiếu lên không gian LDA đã học
X_all_lda = lda.transform(scaler.transform(X))
plt.figure(figsize=(8, 6))
for cls_id, cls_name in enumerate(target_names):
    mask = y == cls_id
    plt.scatter(X_all_lda[mask, 0], X_all_lda[mask, 1], s=55, alpha=0.8, label=cls_name)

plt.xlabel(f"Thành phần phân biệt 1 ({evr[0] * 100:.2f}%)")
plt.ylabel(f"Thành phần phân biệt 2 ({evr[1] * 100:.2f}%)")
plt.title("Dữ liệu Iris sau khi giảm chiều bằng LDA (2D)")
plt.legend(title="Loài hoa")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
