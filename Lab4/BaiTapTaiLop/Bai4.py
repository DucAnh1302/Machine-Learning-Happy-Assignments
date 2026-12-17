# Bài 4. Phân cụm khách hàng dựa trên độ tuổi và chi tiêu với thuật toán K-Means
# Kết hợp phương pháp Elbow và Silhouette Score để chọn số cụm K tối ưu

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Tạo tập dữ liệu khách hàng giả định gồm Độ tuổi và Số tiền chi tiêu (triệu VND/tháng)
rng = np.random.default_rng(42)

# 4 nhóm khách hàng theo hành vi chi tiêu
g1 = pd.DataFrame({"Tuoi": rng.normal(24, 3.0, 40), "ChiTieu_Trieu": rng.normal(4.5, 1.0, 40)})
g2 = pd.DataFrame({"Tuoi": rng.normal(27, 3.5, 35), "ChiTieu_Trieu": rng.normal(14.5, 1.8, 35)})
g3 = pd.DataFrame({"Tuoi": rng.normal(46, 4.5, 40), "ChiTieu_Trieu": rng.normal(17.5, 2.0, 40)})
g4 = pd.DataFrame({"Tuoi": rng.normal(54, 4.5, 35), "ChiTieu_Trieu": rng.normal(6.0, 1.3, 35)})

df = pd.concat([g1, g2, g3, g4], ignore_index=True)
df["Tuoi"] = df["Tuoi"].clip(18, 68).round(0).astype(int)
df["ChiTieu_Trieu"] = df["ChiTieu_Trieu"].clip(1.0, 25.0).round(2)

print(f"Tập dữ liệu khách hàng: {len(df)} mẫu")
print(df.head())

# Chuẩn hóa trước khi đưa vào K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[["Tuoi", "ChiTieu_Trieu"]])

# 2. Phương pháp Elbow (K = 1..10) và Silhouette Score (K = 2..10)
k_range = range(1, 11)
sse = []
sil_scores = {}

print("\nBảng SSE (Elbow) và Silhouette Score theo số cụm K:")
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sse.append(km.inertia_)
    if k >= 2:
        sil = silhouette_score(X_scaled, labels)
        sil_scores[k] = sil
        print(f"  K = {k:2d} | SSE = {km.inertia_:7.2f} | Silhouette = {sil:.4f}")
    else:
        print(f"  K = {k:2d} | SSE = {km.inertia_:7.2f} | Silhouette = N/A")

best_k = max(sil_scores, key=sil_scores.get)
print(f"\nSố cụm K tối ưu theo Elbow & Silhouette: K = {best_k} (Silhouette = {sil_scores[best_k]:.4f})")

# Vẽ biểu đồ Elbow
plt.figure(figsize=(8, 5))
plt.plot(list(k_range), sse, marker="o", linewidth=2)
plt.axvline(x=best_k, color="red", linestyle="--", label=f"Điểm khuỷu tay K = {best_k}")
plt.xticks(list(k_range))
plt.xlabel("Số cụm K")
plt.ylabel("Tổng bình phương sai số (SSE)")
plt.title("Phương pháp Elbow xác định số cụm khách hàng tối ưu")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 3. Thực nghiệm với nhiều giá trị K khác nhau (K = 2, 3, 4, 5) để so sánh trực quan
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, k in zip(axes.ravel(), [2, 3, 4, 5]):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    centers_orig = scaler.inverse_transform(km.cluster_centers_)
    sil = silhouette_score(X_scaled, labels)

    ax.scatter(df["Tuoi"], df["ChiTieu_Trieu"], c=labels, cmap="viridis", s=45, alpha=0.8)
    ax.scatter(
        centers_orig[:, 0], centers_orig[:, 1], c="red", s=180, marker="X", edgecolor="k", label="Tâm cụm"
    )
    ax.set_title(f"K = {k} (SSE = {km.inertia_:.1f}, Silhouette = {sil:.3f})")
    ax.set_xlabel("Độ tuổi")
    ax.set_ylabel("Chi tiêu (Triệu VND/tháng)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

plt.suptitle("So sánh kết quả phân cụm K-Means với các giá trị K khác nhau", fontsize=13)
plt.tight_layout()
plt.show()

# 4. Thống kê chi tiết cho mô hình tối ưu K = best_k
km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cum"] = km_best.fit_predict(X_scaled)

print(f"\nThống kê trung bình theo từng cụm với K = {best_k}:")
summary = df.groupby("Cum").agg(
    SoLuong=("Tuoi", "count"),
    Tuoi_TB=("Tuoi", "mean"),
    ChiTieu_TB=("ChiTieu_Trieu", "mean"),
).round(2)
print(summary)
