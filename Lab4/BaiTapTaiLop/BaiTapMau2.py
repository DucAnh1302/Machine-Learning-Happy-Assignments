# Bài tập mẫu 2: Phân cụm phân cấp dựa trên hai thuộc tính Tuổi và Lương
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage

# Tạo tập dữ liệu mẫu giả định với 2 thuộc tính: Tuổi và Lương
np.random.seed(42)
age = np.random.randint(25, 60, size=20)            # Tuổi từ 25 đến 60
salary = np.random.randint(50000, 150000, size=20)  # Lương từ 50,000 đến 150,000

# Tạo DataFrame để chứa dữ liệu
data = pd.DataFrame({"Age": age, "Salary": salary})

# Hiển thị dữ liệu mẫu
print("5 dòng đầu dữ liệu mẫu:")
print(data.head())

# Trực quan hóa dữ liệu ban đầu
plt.figure(figsize=(8, 5))
plt.scatter(data["Age"], data["Salary"], color="blue", marker="o", s=50)
plt.title("Dữ liệu mẫu - Tuổi và Lương")
plt.xlabel("Tuổi")
plt.ylabel("Lương")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# Phân cụm phân cấp tăng dần, sử dụng phương pháp 'ward'
Z = linkage(data, method="ward")

# Trực quan hóa bằng dendrogram
plt.figure(figsize=(10, 7))
dendrogram(Z, labels=data.index.tolist())
plt.axhline(y=70000, color="red", linestyle="--", label="Ngưỡng cắt = 70,000")
plt.title("Dendrogram của phân cụm phân cấp")
plt.xlabel("Mẫu")
plt.ylabel("Khoảng cách")
plt.legend()
plt.tight_layout()
plt.show()

# Chọn số cụm bằng cách cắt cây dendrogram tại ngưỡng khoảng cách
max_distance = 70000
clusters = fcluster(Z, max_distance, criterion="distance")

# Thêm kết quả phân cụm vào DataFrame
data["Cluster"] = clusters

# Hiển thị dữ liệu sau khi phân cụm
print("\nDữ liệu sau khi phân cụm:")
print(data)
print("\nSố lượng mẫu trong từng cụm:")
print(data["Cluster"].value_counts().sort_index())

# Trực quan hóa dữ liệu sau phân cụm
plt.figure(figsize=(8, 5))
plt.scatter(data["Age"], data["Salary"], c=data["Cluster"], cmap="prism", marker="o", s=50)
plt.title("Kết quả phân cụm phân cấp dựa trên Tuổi và Lương")
plt.xlabel("Tuổi")
plt.ylabel("Lương")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
