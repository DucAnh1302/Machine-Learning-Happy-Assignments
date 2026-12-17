# Bài 4. Phân cụm dữ liệu Iris bằng thuật toán K-Means
# Yêu cầu:
# 1. Áp dụng K-Means để phân cụm các loài hoa Iris.
# 2. So sánh kết quả phân cụm với nhãn loài thực tế để đánh giá độ chính xác.
# 3. Trực quan hóa kết quả phân cụm và nhãn thực tế.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# 1. Tải dữ liệu Iris
iris = load_iris()
X = iris.data
y_true = iris.target
target_names = iris.target_names
feature_names = iris.feature_names

df = pd.DataFrame(X, columns=feature_names)
df["NhanThucTe"] = y_true
print(f"Bộ dữ liệu Iris: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng, 3 loài: {[str(n) for n in target_names]}")


def anh_xa_nhan_cum(y_real, y_cluster):
    """
    Vì K-Means gán số thứ tự cụm (0, 1, 2) ngẫu nhiên nên cần ánh xạ tối ưu
    sang nhãn loài thực tế bằng thuật toán Hungarian để tính đúng Accuracy.
    """
    cm_raw = confusion_matrix(y_real, y_cluster)
    row_ind, col_ind = linear_sum_assignment(-cm_raw)
    mapping = {int(cluster_id): int(true_id) for true_id, cluster_id in zip(row_ind, col_ind)}
    y_mapped = np.array([mapping[c] for c in y_cluster])
    return y_mapped, mapping


# 2. Kiểm tra số cụm bằng phương pháp Elbow (K = 1..10)
sse = []
k_range = range(1, 11)
print("\nKiểm tra Elbow (dữ liệu gốc Iris):")
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    sse.append(km.inertia_)
    if k >= 2:
        sil = silhouette_score(X, labels)
        print(f"  K = {k:2d} | SSE = {km.inertia_:6.2f} | Silhouette = {sil:.4f}")
    else:
        print(f"  K = {k:2d} | SSE = {km.inertia_:6.2f} | Silhouette = N/A")

# 3. Huấn luyện K-Means (K = 3) trên dữ liệu gốc và so sánh với dữ liệu đã chuẩn hóa
km_raw = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters_raw = km_raw.fit_predict(X)
y_pred_raw, map_raw = anh_xa_nhan_cum(y_true, clusters_raw)
acc_raw = accuracy_score(y_true, y_pred_raw)
ari_raw = adjusted_rand_score(y_true, clusters_raw)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
km_scaled = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters_scaled = km_scaled.fit_predict(X_scaled)
y_pred_scaled, map_scaled = anh_xa_nhan_cum(y_true, clusters_scaled)
acc_scaled = accuracy_score(y_true, y_pred_scaled)
ari_scaled = adjusted_rand_score(y_true, clusters_scaled)

print("\n" + "=" * 60)
print("SO SÁNH K-MEANS (K = 3) TRƯỚC VÀ SAU CHUẨN HÓA TRÊN IRIS")
print("=" * 60)
print(f"Dữ liệu gốc (chưa scale): Accuracy = {acc_raw * 100:.2f}% | ARI = {ari_raw:.4f} | Ánh xạ cụm: {map_raw}")
print(f"Sau StandardScaler:       Accuracy = {acc_scaled * 100:.2f}% | ARI = {ari_scaled:.4f} | Ánh xạ cụm: {map_scaled}")

# Chọn mô hình đạt độ chính xác cao hơn để hiển thị báo cáo chi tiết
cm = confusion_matrix(y_true, y_pred_raw)
print("\nMa trận nhầm lẫn (K-Means dữ liệu gốc vs Nhãn thực tế):")
print(cm)
print("\nBáo cáo đánh giá sau khi ánh xạ nhãn cụm:")
print(classification_report(y_true, y_pred_raw, target_names=target_names))

# 4. Trực quan hóa: Elbow, So sánh Phân cụm K-Means vs Nhãn thực tế và Ma trận nhầm lẫn
plt.figure(figsize=(7, 4.5))
plt.plot(list(k_range), sse, marker="o", linewidth=2)
plt.axvline(x=3, color="red", linestyle="--", label="K = 3 (điểm khuỷu tay)")
plt.xticks(list(k_range))
plt.xlabel("Số cụm K")
plt.ylabel("Tổng bình phương sai số (SSE)")
plt.title("Phương pháp Elbow trên bộ dữ liệu Iris")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Biểu đồ 1: Nhãn thực tế (Petal Length vs Petal Width)
for cls_id, cls_name in enumerate(target_names):
    mask = y_true == cls_id
    axes[0].scatter(X[mask, 2], X[mask, 3], s=55, alpha=0.85, label=cls_name)
axes[0].set_title("Nhãn loài thực tế (Petal Length vs Width)")
axes[0].set_xlabel("Petal Length (cm)")
axes[0].set_ylabel("Petal Width (cm)")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.4)

# Biểu đồ 2: Kết quả phân cụm K-Means (đã ánh xạ nhãn) + tâm cụm
for cls_id, cls_name in enumerate(target_names):
    mask = y_pred_raw == cls_id
    axes[1].scatter(X[mask, 2], X[mask, 3], s=55, alpha=0.85, label=f"Cụm -> {cls_name}")
centers = km_raw.cluster_centers_
axes[1].scatter(centers[:, 2], centers[:, 3], c="red", s=180, marker="X", edgecolor="k", label="Tâm cụm")
axes[1].set_title(f"Kết quả phân cụm K-Means (Acc: {acc_raw * 100:.2f}%)")
axes[1].set_xlabel("Petal Length (cm)")
axes[1].set_ylabel("Petal Width (cm)")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

# Biểu đồ 3: Ma trận nhầm lẫn
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names,
    ax=axes[2],
)
axes[2].set_title("Ma trận nhầm lẫn (K-Means vs Thực tế)")
axes[2].set_xlabel("Cụm dự đoán (sau ánh xạ)")
axes[2].set_ylabel("Nhãn thực tế")

plt.tight_layout()
plt.show()
