# Bài 1. Phân cụm phân cấp với dữ liệu khách hàng (Tuổi, Thu nhập hàng năm, Điểm tín dụng)
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.preprocessing import StandardScaler

# 1. Tạo dữ liệu mẫu và lưu CSV (nếu chưa có), sau đó đọc lại từ file CSV
data_dir = Path(__file__).resolve().parent / "dataset"
csv_path = data_dir / "khach_hang_bai1.csv"

if not csv_path.exists():
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # Nhóm 1: Khách hàng trẻ, thu nhập vừa phải, điểm tín dụng trung bình
    n1 = 20
    g1 = pd.DataFrame(
        {
            "Tuoi": rng.integers(22, 31, size=n1),
            "ThuNhap_TrieuVND": rng.integers(120, 240, size=n1),
            "DiemTinDung": rng.integers(520, 640, size=n1),
        }
    )

    # Nhóm 2: Khách hàng trung niên, thu nhập khá, điểm tín dụng tốt
    n2 = 20
    g2 = pd.DataFrame(
        {
            "Tuoi": rng.integers(33, 48, size=n2),
            "ThuNhap_TrieuVND": rng.integers(320, 520, size=n2),
            "DiemTinDung": rng.integers(680, 770, size=n2),
        }
    )

    # Nhóm 3: Khách hàng lớn tuổi/thu nhập cao, điểm tín dụng rất tốt
    n3 = 20
    g3 = pd.DataFrame(
        {
            "Tuoi": rng.integers(45, 63, size=n3),
            "ThuNhap_TrieuVND": rng.integers(650, 950, size=n3),
            "DiemTinDung": rng.integers(780, 850, size=n3),
        }
    )

    df_init = pd.concat([g1, g2, g3], ignore_index=True)
    df_init = df_init.sample(frac=1, random_state=42).reset_index(drop=True)
    df_init.insert(0, "MaKH", [f"KH{i:02d}" for i in range(1, len(df_init) + 1)])
    df_init.to_csv(csv_path, index=False)

df = pd.read_csv(csv_path)
print(f"Đã tải dữ liệu khách hàng từ: {csv_path.name} ({len(df)} mẫu)")
print(df.head())

# 2. Chuẩn hóa dữ liệu trước khi tính khoảng cách (vì 3 thuộc tính khác đơn vị đo)
features = ["Tuoi", "ThuNhap_TrieuVND", "DiemTinDung"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# 3. Phân cụm phân cấp với phương pháp 'ward' và vẽ dendrogram
Z = linkage(X_scaled, method="ward")

plt.figure(figsize=(12, 6))
dendrogram(Z, labels=df["MaKH"].tolist(), leaf_rotation=90, leaf_font_size=8)
plt.axhline(y=6.0, color="red", linestyle="--", label="Ngưỡng cắt chọn 3 cụm")
plt.title("Dendrogram phân cụm phân cấp khách hàng")
plt.xlabel("Mã khách hàng")
plt.ylabel("Khoảng cách Ward")
plt.legend()
plt.tight_layout()
plt.show()

# 4. Chọn số cụm thích hợp (3 cụm dựa trên dendrogram) và thống kê từng cụm
n_clusters = 3
df["Cum"] = fcluster(Z, t=n_clusters, criterion="maxclust")

print("\nSố lượng khách hàng theo từng cụm:")
print(df["Cum"].value_counts().sort_index())

print("\nGiá trị trung bình các thuộc tính theo từng cụm:")
summary = df.groupby("Cum")[features].mean().round(2)
print(summary)

# Trực quan hóa kết quả phân cụm
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

scatter1 = axes[0].scatter(
    df["Tuoi"], df["ThuNhap_TrieuVND"], c=df["Cum"], cmap="viridis", s=65, edgecolor="k"
)
axes[0].set_title("Phân cụm khách hàng: Tuổi vs Thu nhập")
axes[0].set_xlabel("Tuổi")
axes[0].set_ylabel("Thu nhập hàng năm (Triệu VND)")
axes[0].grid(True, linestyle="--", alpha=0.4)

scatter2 = axes[1].scatter(
    df["ThuNhap_TrieuVND"], df["DiemTinDung"], c=df["Cum"], cmap="viridis", s=65, edgecolor="k"
)
axes[1].set_title("Phân cụm khách hàng: Thu nhập vs Điểm tín dụng")
axes[1].set_xlabel("Thu nhập hàng năm (Triệu VND)")
axes[1].set_ylabel("Điểm tín dụng")
axes[1].grid(True, linestyle="--", alpha=0.4)

fig.colorbar(scatter2, ax=axes, label="Cụm", shrink=0.85)
plt.suptitle("Kết quả phân cụm phân cấp khách hàng (3 cụm)", fontsize=13)
plt.show()
