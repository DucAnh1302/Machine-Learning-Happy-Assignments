# Bài tập mẫu 3: Thuật toán K-Means phân cụm dữ liệu 2D và phương pháp Elbow
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# Tạo dữ liệu mẫu với 300 điểm và 4 cụm
X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)

# Hiển thị dữ liệu bằng biểu đồ phân tán
plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], s=50)
plt.title("Dữ liệu mẫu")
plt.tight_layout()
plt.show()

# Khởi tạo và huấn luyện mô hình KMeans với số cụm K = 3 (như ví dụ trong đề)
kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)
kmeans.fit(X)

# Dự đoán cụm cho mỗi điểm dữ liệu
y_kmeans = kmeans.predict(X)
centers = kmeans.cluster_centers_

print("Tâm các cụm với K = 3:")
print(np.round(centers, 3))
print(f"SSE (inertia) với K = 3: {kmeans.inertia_:.2f}")

# Trực quan hóa kết quả phân cụm với K = 3
plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap="viridis")
plt.scatter(centers[:, 0], centers[:, 1], c="red", s=200, alpha=0.75, marker="X", label="Tâm cụm")
plt.title("Kết quả phân cụm với K-Means (K = 3)")
plt.legend()
plt.tight_layout()
plt.show()

# Dùng phương pháp Elbow để xác định K tối ưu
sse = []
k_range = range(1, 11)
print("\nBảng giá trị SSE theo K (phương pháp Elbow):")
for k in k_range:
    km = KMeans(n_clusters=k, random_state=0, n_init=10)
    km.fit(X)
    sse.append(km.inertia_)
    print(f"  K = {k:2d} | SSE = {km.inertia_:8.2f}")

# Vẽ biểu đồ Elbow
plt.figure(figsize=(8, 5))
plt.plot(k_range, sse, marker="o")
plt.xticks(list(k_range))
plt.xlabel("Số cụm K")
plt.ylabel("Tổng bình phương sai số (SSE)")
plt.title("Phương pháp Elbow để xác định số cụm K")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
