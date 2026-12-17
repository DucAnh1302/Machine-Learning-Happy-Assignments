# Bài 1. Sử dụng PCA để xác định số lượng thành phần chính cần thiết trên tập Wine
# Yêu cầu:
# 1. Tải tập dữ liệu Wine từ sklearn.datasets.
# 2. Chuẩn hóa dữ liệu trước khi thực hiện PCA.
# 3. Tính toán tỷ lệ phương sai giữ lại (explained variance ratio) cho từng thành phần chính.
# 4. Vẽ biểu đồ Scree Plot và tích lũy phương sai để xác định số thành phần chính giữ lại >= 95% phương sai.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Tải tập dữ liệu Wine (178 mẫu, 13 đặc trưng hóa học, 3 lớp rượu)
wine = load_wine()
X = wine.data
y = wine.target
target_names = wine.target_names

print(f"Bộ dữ liệu Wine: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng, {len(target_names)} lớp")

# 2. Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Chạy PCA trên toàn bộ 13 thành phần để khảo sát phương sai
pca_full = PCA()
X_pca_full = pca_full.fit_transform(X_scaled)

evr = pca_full.explained_variance_ratio_
cum_evr = np.cumsum(evr)
eigenvalues = pca_full.explained_variance_

df_variance = pd.DataFrame(
    {
        "ThanhPhan": [f"PC{i}" for i in range(1, len(evr) + 1)],
        "Eigenvalue": np.round(eigenvalues, 4),
        "PhuongSai_Rieng (%)": np.round(evr * 100, 2),
        "PhuongSai_TichLuy (%)": np.round(cum_evr * 100, 2),
    }
)

print("\nBảng phương sai của từng thành phần chính trên tập Wine:")
print(df_variance.to_string(index=False))

# Xác định số lượng thành phần chính nhỏ nhất đạt ngưỡng >= 95% phương sai
threshold = 0.95
n_needed = int(np.argmax(cum_evr >= threshold) + 1)

print(
    f"\nSố lượng thành phần chính cần thiết để giữ lại ít nhất {threshold * 100:.0f}% phương sai: "
    f"k = {n_needed} (tích lũy đạt {cum_evr[n_needed - 1] * 100:.2f}%)"
)

# Huấn luyện lại PCA với đúng số chiều vừa tìm được
pca_95 = PCA(n_components=n_needed)
X_pca_95 = pca_95.fit_transform(X_scaled)
print(f"Kích thước dữ liệu sau khi giảm chiều: {X.shape} -> {X_pca_95.shape}")

# 4. Vẽ biểu đồ Scree Plot kết hợp đường phương sai tích lũy và hình chiếu 2D đầu tiên
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

pcs = np.arange(1, len(evr) + 1)
axes[0].bar(pcs, evr * 100, alpha=0.75, color="#42a5f5", edgecolor="k", label="Phương sai riêng lẻ (%)")
axes[0].plot(
    pcs,
    cum_evr * 100,
    marker="o",
    color="#d32f2f",
    linewidth=2,
    label="Phương sai tích lũy (%)",
)
axes[0].axhline(y=95.0, color="green", linestyle="--", linewidth=1.5, label="Ngưỡng 95% phương sai")
axes[0].axvline(x=n_needed, color="purple", linestyle=":", linewidth=1.8, label=f"Chọn k = {n_needed} ({cum_evr[n_needed - 1] * 100:.2f}%)")
axes[0].set_xticks(pcs)
axes[0].set_ylim(0, 105)
axes[0].set_xlabel("Thành phần chính (PC)")
axes[0].set_ylabel("Tỷ lệ phương sai (%)")
axes[0].set_title("Biểu đồ Scree Plot và tích lũy phương sai (Wine)")
axes[0].legend(loc="center right", fontsize=8.5)
axes[0].grid(True, linestyle="--", alpha=0.4)

for cls_id, cls_name in enumerate(target_names):
    mask = y == cls_id
    axes[1].scatter(X_pca_full[mask, 0], X_pca_full[mask, 1], s=50, alpha=0.85, label=cls_name)
axes[1].set_xlabel(f"PC1 ({evr[0] * 100:.2f}%)")
axes[1].set_ylabel(f"PC2 ({evr[1] * 100:.2f}%)")
axes[1].set_title("Hình chiếu dữ liệu Wine trên 2 thành phần chính đầu (PC1 - PC2)")
axes[1].legend(title="Lớp rượu")
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
