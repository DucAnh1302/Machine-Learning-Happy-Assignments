# Bài 2. Giảm chiều dữ liệu Iris từ 4 xuống 2 và 3 với PCA
# Yêu cầu:
# 1. Sử dụng PCA để giảm số chiều xuống còn 2 và 3.
# 2. Trực quan hóa dữ liệu sau khi giảm chiều trong không gian 2 chiều và 3 chiều.
# 3. So sánh tỷ lệ phương sai giữ lại giữa PCA 2D và PCA 3D.

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Tải và chuẩn hóa dữ liệu Iris (150 mẫu, 4 đặc trưng)
iris = load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Áp dụng PCA giảm từ 4 chiều xuống 2 chiều và 3 chiều
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)

pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_scaled)

# 3. So sánh tỷ lệ phương sai giữ lại giữa PCA 2D và PCA 3D
evr_2d = pca_2d.explained_variance_ratio_
evr_3d = pca_3d.explained_variance_ratio_
sum_2d = evr_2d.sum() * 100
sum_3d = evr_3d.sum() * 100

print("Phương sai từng thành phần chính (Iris):")
for idx, ratio in enumerate(evr_3d, start=1):
    print(f"  PC{idx}: {ratio * 100:.2f}%")

df_compare = pd.DataFrame(
    [
        {
            "MoHinh": "PCA 2D (4 -> 2 chiều)",
            "SoChieu": 2,
            "PhuongSai_GiuLai (%)": round(sum_2d, 2),
            "PhuongSai_MatDi (%)": round(100.0 - sum_2d, 2),
        },
        {
            "MoHinh": "PCA 3D (4 -> 3 chiều)",
            "SoChieu": 3,
            "PhuongSai_GiuLai (%)": round(sum_3d, 2),
            "PhuongSai_MatDi (%)": round(100.0 - sum_3d, 2),
        },
    ]
)

print("\nBảng so sánh tỷ lệ phương sai giữ lại giữa PCA 2D và PCA 3D:")
print(df_compare.to_string(index=False))
print(f"\nTăng từ 2D lên 3D giúp giữ thêm {sum_3d - sum_2d:.2f}% phương sai (từ PC3).")

# 4. Trực quan hóa dữ liệu trong không gian 2D và 3D đặt cạnh nhau
fig = plt.figure(figsize=(14, 6))
colors = ["#1e88e5", "#43a047", "#e53935"]

ax1 = fig.add_subplot(1, 2, 1)
for cls_id, (cls_name, color) in enumerate(zip(target_names, colors)):
    mask = y == cls_id
    ax1.scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], c=color, s=50, alpha=0.85, label=cls_name)
ax1.set_xlabel(f"PC1 ({evr_2d[0] * 100:.2f}%)")
ax1.set_ylabel(f"PC2 ({evr_2d[1] * 100:.2f}%)")
ax1.set_title(f"PCA 2D trên Iris (Giữ lại {sum_2d:.2f}% phương sai)")
ax1.legend(title="Loài hoa")
ax1.grid(True, linestyle="--", alpha=0.4)

ax2 = fig.add_subplot(1, 2, 2, projection="3d")
for cls_id, (cls_name, color) in enumerate(zip(target_names, colors)):
    mask = y == cls_id
    ax2.scatter(
        X_pca_3d[mask, 0],
        X_pca_3d[mask, 1],
        X_pca_3d[mask, 2],
        c=color,
        s=45,
        alpha=0.85,
        label=cls_name,
    )
ax2.set_xlabel(f"PC1 ({evr_3d[0] * 100:.2f}%)")
ax2.set_ylabel(f"PC2 ({evr_3d[1] * 100:.2f}%)")
ax2.set_zlabel(f"PC3 ({evr_3d[2] * 100:.2f}%)")
ax2.set_title(f"PCA 3D trên Iris (Giữ lại {sum_3d:.2f}% phương sai)")
ax2.legend(title="Loài hoa", loc="upper left")

plt.tight_layout()
plt.show()
