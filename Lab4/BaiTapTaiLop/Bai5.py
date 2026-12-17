# Bài 5. Phân cụm sản phẩm dựa trên phản hồi khách hàng với thuật toán K-Means
# Thuộc tính (thang 1-5): ChatLuong, MucGia (5 = giá rất cao, 1 = giá rẻ), MauMa, DoBen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Tạo tập dữ liệu phản hồi của 40 sản phẩm (4 nhóm đặc trưng rõ ràng)
rng = np.random.default_rng(42)

# Nhóm A: Chất lượng tốt, bền, mẫu mã đẹp, giá hợp lý
g_a = pd.DataFrame(
    {
        "ChatLuong": rng.uniform(4.2, 4.9, 10),
        "MucGia": rng.uniform(2.5, 3.4, 10),
        "MauMa": rng.uniform(4.1, 4.8, 10),
        "DoBen": rng.uniform(4.3, 4.9, 10),
    }
)
# Nhóm B: Giá cao nhưng chất lượng và độ bền kém
g_b = pd.DataFrame(
    {
        "ChatLuong": rng.uniform(1.6, 2.5, 10),
        "MucGia": rng.uniform(4.2, 4.9, 10),
        "MauMa": rng.uniform(3.0, 3.8, 10),
        "DoBen": rng.uniform(1.5, 2.4, 10),
    }
)
# Nhóm C: Mẫu mã đẹp, giá dễ chịu nhưng độ bền thấp
g_c = pd.DataFrame(
    {
        "ChatLuong": rng.uniform(3.1, 3.8, 10),
        "MucGia": rng.uniform(2.0, 2.9, 10),
        "MauMa": rng.uniform(4.3, 4.9, 10),
        "DoBen": rng.uniform(1.8, 2.6, 10),
    }
)
# Nhóm D: Giá rẻ, chất lượng & độ bền trung bình, mẫu mã đơn giản
g_d = pd.DataFrame(
    {
        "ChatLuong": rng.uniform(2.8, 3.5, 10),
        "MucGia": rng.uniform(1.3, 2.1, 10),
        "MauMa": rng.uniform(2.0, 2.8, 10),
        "DoBen": rng.uniform(3.0, 3.8, 10),
    }
)

df = pd.concat([g_a, g_b, g_c, g_d], ignore_index=True)
df = df.round(2).sample(frac=1, random_state=42).reset_index(drop=True)
df.insert(0, "MaSP", [f"SP{i:02d}" for i in range(1, len(df) + 1)])

features = ["ChatLuong", "MucGia", "MauMa", "DoBen"]
print("10 sản phẩm đầu trong tập dữ liệu phản hồi:")
print(df.head(10).to_string(index=False))

# 2. Chuẩn hóa dữ liệu và xác định K bằng Elbow + Silhouette
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

sse = []
k_range = range(1, 9)
sil_scores = {}

print("\nKiểm tra số cụm K (Elbow & Silhouette):")
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sse.append(km.inertia_)
    if k >= 2:
        sil = silhouette_score(X_scaled, labels)
        sil_scores[k] = sil
        print(f"  K = {k} | SSE = {km.inertia_:6.2f} | Silhouette = {sil:.4f}")
    else:
        print(f"  K = {k} | SSE = {km.inertia_:6.2f} | Silhouette = N/A")

best_k = max(sil_scores, key=sil_scores.get)
print(f"\nChọn số cụm tối ưu: K = {best_k} (Silhouette = {sil_scores[best_k]:.4f})")

# 3. Huấn luyện K-Means với K tối ưu
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cum"] = km_final.fit_predict(X_scaled)

summary = df.groupby("Cum")[features].mean().round(2)
summary["SoSP"] = df.groupby("Cum")["MaSP"].count()
print("\nĐiểm đánh giá trung bình theo từng cụm sản phẩm:")
print(summary)

# 4. Nhận xét và đề xuất cải tiến tự động dựa trên đặc điểm trung bình của từng cụm
print("\nNhận xét và đề xuất cải tiến cho từng cụm:")
for cum_id, row in summary.iterrows():
    if row["ChatLuong"] >= 4.0 and row["DoBen"] >= 4.0:
        nhan_xet = "Chất lượng tốt, độ bền cao, mẫu mã đẹp và mức giá hợp lý."
        de_xuat = "Giữ ổn định chất lượng sản xuất, đẩy mạnh truyền thông làm nhóm sản phẩm chủ lực."
    elif row["MucGia"] >= 4.0 and row["ChatLuong"] <= 2.8:
        nhan_xet = "Giá bán cao nhưng chất lượng và độ bền bị khách hàng đánh giá kém."
        de_xuat = "Rà soát lại vật liệu, quy trình kiểm định chất lượng và điều chỉnh lại mức giá cho tương xứng."
    elif row["MauMa"] >= 4.0 and row["DoBen"] <= 2.8:
        nhan_xet = "Mẫu mã bắt mắt, giá dễ tiếp cận nhưng độ bền còn thấp."
        de_xuat = "Nâng cấp chất liệu và gia cố hoàn thiện sản phẩm để kéo dài tuổi thọ sử dụng."
    else:
        nhan_xet = "Mức giá rẻ, chất lượng và độ bền ở mức ổn nhưng thiết kế mẫu mã chưa nổi bật."
        de_xuat = "Cải tiến kiểu dáng, màu sắc và bao bì để tăng sức hút mà không làm đội chi phí nhiều."

    sp_mau = ", ".join(df[df["Cum"] == cum_id]["MaSP"].head(5).tolist())
    print(f"\n- Cụm {cum_id} ({int(row['SoSP'])} SP, ví dụ: {sp_mau}...):")
    print(f"  + Nhận xét: {nhan_xet}")
    print(f"  + Đề xuất:  {de_xuat}")

# 5. Trực quan hóa: biểu đồ Elbow và biểu đồ cột điểm trung bình theo từng cụm
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(list(k_range), sse, marker="o", linewidth=2)
axes[0].axvline(x=best_k, color="red", linestyle="--", label=f"K tối ưu = {best_k}")
axes[0].set_xticks(list(k_range))
axes[0].set_title("Phương pháp Elbow (Phân cụm sản phẩm)")
axes[0].set_xlabel("Số cụm K")
axes[0].set_ylabel("SSE")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.4)

summary[features].plot(kind="bar", ax=axes[1], rot=0)
axes[1].set_title("Điểm trung bình 4 tiêu chí theo từng cụm sản phẩm")
axes[1].set_xlabel("Cụm")
axes[1].set_ylabel("Điểm đánh giá (1 - 5)")
axes[1].set_ylim(0, 5.5)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].legend(title="Tiêu chí", fontsize=8)

plt.tight_layout()
plt.show()
