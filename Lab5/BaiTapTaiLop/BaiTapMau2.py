# Bài tập mẫu 2: Kết hợp PCA với thuật toán phân lớp SVM trên tập Iris
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Tải tập dữ liệu Iris
data = load_iris()
X = data.data
y = data.target
target_names = data.target_names

# 2. Chia dữ liệu 70% train / 30% test trước khi fit scaler và PCA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. Chuẩn hóa và giảm chiều xuống 2 thành phần chính (fit trên tập train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

evr = pca.explained_variance_ratio_
print(f"Tỷ lệ phương sai giữ lại (trên tập train): PC1 = {evr[0] * 100:.2f}%, PC2 = {evr[1] * 100:.2f}%")
print(f"Tổng tỷ lệ phương sai giữ lại: {evr.sum() * 100:.2f}%")

# 4. Huấn luyện mô hình SVM tuyến tính trên dữ liệu đã giảm chiều
svm_model = SVC(kernel="linear", C=1.0, random_state=42)
svm_model.fit(X_train_pca, y_train)
y_pred = svm_model.predict(X_test_pca)

# 5. Đánh giá độ chính xác và ma trận nhầm lẫn
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"\nĐộ chính xác của SVM sau khi giảm chiều bằng PCA: {accuracy * 100:.2f}%")
print("Ma trận nhầm lẫn:")
print(conf_matrix)
print("\nBáo cáo phân loại:")
print(classification_report(y_test, y_pred, target_names=target_names))

plt.figure(figsize=(6, 4.5))
sns.heatmap(
    conf_matrix,
    annot=True,
    cmap="Blues",
    fmt="d",
    xticklabels=target_names,
    yticklabels=target_names,
)
plt.xlabel("Dự đoán")
plt.ylabel("Thực tế")
plt.title(f"Ma trận nhầm lẫn SVM sau PCA 2D (Acc: {accuracy * 100:.2f}%)")
plt.tight_layout()
plt.show()
