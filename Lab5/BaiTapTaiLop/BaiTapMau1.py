# Bài tập mẫu 1: Sử dụng PCA để giảm chiều dữ liệu trên tập Iris
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Tải tập dữ liệu Iris (150 mẫu, 4 đặc trưng, 3 loài hoa)
data = load_iris()
X = data.data
y = data.target
target_names = data.target_names

# 2. Chuẩn hóa dữ liệu về trung bình 0, độ lệch chuẩn 1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Khởi tạo PCA với 2 thành phần chính
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 4. Kiểm tra tỷ lệ phương sai giữ lại
evr = pca.explained_variance_ratio_
print(f"Bộ dữ liệu Iris: {X.shape[0]} mẫu, giảm từ {X.shape[1]} chiều xuống {X_pca.shape[1]} chiều")
print(f"Tỷ lệ phương sai giữ lại bởi từng thành phần: PC1 = {evr[0] * 100:.2f}%, PC2 = {evr[1] * 100:.2f}%")
print(f"Tổng tỷ lệ phương sai giữ lại: {evr.sum() * 100:.2f}%")

# 5. Hiển thị dữ liệu trên không gian 2 thành phần chính
plt.figure(figsize=(8, 6))
for cls_id, cls_name in enumerate(target_names):
    mask = y == cls_id
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], s=55, alpha=0.85, label=cls_name)

plt.xlabel(f"Thành phần chính 1 ({evr[0] * 100:.2f}% phương sai)")
plt.ylabel(f"Thành phần chính 2 ({evr[1] * 100:.2f}% phương sai)")
plt.title("Dữ liệu Iris sau khi giảm chiều bằng PCA (2D)")
plt.legend(title="Loài hoa")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
