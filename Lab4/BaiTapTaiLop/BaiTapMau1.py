# Bài tập mẫu 1: Minh họa cây phân cụm phân cấp (Hierarchical Clustering - Dendrogram)
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.datasets import make_blobs

# Tạo dữ liệu mẫu ngẫu nhiên (15 mẫu dữ liệu, 3 cụm)
X, y = make_blobs(n_samples=15, centers=3, random_state=42)

# Thực hiện phân cụm phân cấp tăng dần với phương pháp liên kết 'ward'
Z = linkage(X, method="ward")

print("Kích thước dữ liệu mẫu:", X.shape)
print("Ma trận liên kết Z (5 bước gộp cuối):")
print(np.round(Z[-5:], 3))

# Vẽ dendrogram
plt.figure(figsize=(10, 7))
dendrogram(Z)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Sample index")
plt.ylabel("Distance")
plt.tight_layout()
plt.show()
