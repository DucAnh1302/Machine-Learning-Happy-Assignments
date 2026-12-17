# Bài 1. Kết hợp PCA và K-Means để phân cụm dữ liệu chữ số viết tay (Digits)
# Yêu cầu:
# 1. Tải tập dữ liệu Digits từ sklearn.datasets.
# 2. Sử dụng PCA để giảm chiều dữ liệu xuống còn 2 và trực quan hóa các cụm.
# 3. Sử dụng K-Means để phân cụm dữ liệu sau khi giảm chiều.
# 4. So sánh kết quả phân cụm với nhãn thực tế của dữ liệu Digits và hiển thị độ chính xác.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, adjusted_rand_score, confusion_matrix, silhouette_score
from sklearn.preprocessing import StandardScaler


def anh_xa_nhan_cum(y_true, y_cluster):
    """Ánh xạ tối ưu chỉ số cụm K-Means sang nhãn thực tế 0..9 bằng thuật toán Hungarian."""
    cm_raw = confusion_matrix(y_true, y_cluster)
    row_ind, col_ind = linear_sum_assignment(-cm_raw)
    mapping = {int(cluster_id): int(true_id) for true_id, cluster_id in zip(row_ind, col_ind)}
    y_mapped = np.array([mapping[c] for c in y_cluster])
    return y_mapped, mapping


# 1. Tải dữ liệu Digits (1797 ảnh 8x8 -> 64 đặc trưng, 10 lớp từ 0 đến 9)
digits = load_digits()
X = digits.data
y_true = digits.target
class_labels = [str(i) for i in range(10)]

print(f"Bộ dữ liệu Digits: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng, {len(class_labels)} lớp (0-9)")

# 2. Chuẩn hóa và giảm từ 64 chiều xuống 2 chiều bằng PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
evr = pca.explained_variance_ratio_

print(
    f"Phương sai giữ lại sau PCA 2D: PC1 = {evr[0] * 100:.2f}%, "
    f"PC2 = {evr[1] * 100:.2f}% (Tổng = {evr.sum() * 100:.2f}%)"
)

# 3. Phân cụm K-Means (K = 10) trên không gian PCA 2D và đối chiếu với không gian 64 chiều
kmeans_pca = KMeans(n_clusters=10, random_state=42, n_init=10)
clusters_pca = kmeans_pca.fit_predict(X_pca)
y_pred_pca, mapping_pca = anh_xa_nhan_cum(y_true, clusters_pca)

acc_pca = accuracy_score(y_true, y_pred_pca)
ari_pca = adjusted_rand_score(y_true, clusters_pca)
sil_pca = silhouette_score(X_pca, clusters_pca)

kmeans_64d = KMeans(n_clusters=10, random_state=42, n_init=10)
clusters_64d = kmeans_64d.fit_predict(X_scaled)
y_pred_64d, _ = anh_xa_nhan_cum(y_true, clusters_64d)
acc_64d = accuracy_score(y_true, y_pred_64d)
ari_64d = adjusted_rand_score(y_true, clusters_64d)

df_compare = pd.DataFrame(
    [
        {
            "KhongGian": "Sau PCA 2D (64 -> 2 chiều)",
            "Accuracy_SauAnhXa (%)": round(acc_pca * 100, 2),
            "ARI": round(ari_pca, 4),
            "Silhouette_2D": round(sil_pca, 4),
        },
        {
            "KhongGian": "Dữ liệu chuẩn hóa 64 chiều",
            "Accuracy_SauAnhXa (%)": round(acc_64d * 100, 2),
            "ARI": round(ari_64d, 4),
            "Silhouette_2D": np.nan,
        },
    ]
)

print("\nBảng đánh giá kết quả phân cụm K-Means (K = 10) so với nhãn thực tế:")
print(df_compare.to_string(index=False))
print("\nÁnh xạ chỉ số cụm K-Means -> chữ số thực tế (PCA 2D):", mapping_pca)

cm = confusion_matrix(y_true, y_pred_pca)
print("\nMa trận nhầm lẫn của K-Means trên không gian PCA 2D (sau ánh xạ nhãn):")
print(cm)

# 4. Trực quan hóa các cụm K-Means, nhãn thực tế trên mặt phẳng PCA 2D và ma trận nhầm lẫn
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred_pca, cmap="tab10", s=16, alpha=0.75)
centers = kmeans_pca.cluster_centers_
axes[0].scatter(centers[:, 0], centers[:, 1], c="red", s=160, marker="X", edgecolor="k", label="Tâm cụm")
axes[0].set_title(f"Phân cụm K-Means trên PCA 2D (Acc: {acc_pca * 100:.2f}%)")
axes[0].set_xlabel(f"PC1 ({evr[0] * 100:.2f}%)")
axes[0].set_ylabel(f"PC2 ({evr[1] * 100:.2f}%)")
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle="--", alpha=0.35)

scatter2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=y_true, cmap="tab10", s=16, alpha=0.75)
axes[1].set_title("Nhãn chữ số thực tế (0 - 9) trên PCA 2D")
axes[1].set_xlabel(f"PC1 ({evr[0] * 100:.2f}%)")
axes[1].set_ylabel(f"PC2 ({evr[1] * 100:.2f}%)")
fig.colorbar(scatter2, ax=axes[1], ticks=range(10), label="Chữ số")
axes[1].grid(True, linestyle="--", alpha=0.35)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels,
    cbar=False,
    ax=axes[2],
)
axes[2].set_title("Ma trận nhầm lẫn (K-Means PCA 2D vs Nhãn thật)")
axes[2].set_xlabel("Chữ số dự đoán (sau ánh xạ cụm)")
axes[2].set_ylabel("Chữ số thực tế")

plt.tight_layout()
plt.show()
