# Bài 2. Phân cụm phân cấp sinh viên dựa trên điểm số các môn học (Toán, Vật lý, Hóa học, Sinh học)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.preprocessing import StandardScaler

# 1. Tạo dữ liệu điểm số mẫu của 24 sinh viên
rng = np.random.default_rng(42)

# 4 nhóm học lực điển hình: giỏi đều, thiên Toán-Lý, thiên Hóa-Sinh, trung bình-yếu
nhom_gioi = pd.DataFrame(
    {
        "Toan": rng.uniform(8.5, 9.8, 6),
        "VatLy": rng.uniform(8.3, 9.6, 6),
        "HoaHoc": rng.uniform(8.4, 9.7, 6),
        "SinhHoc": rng.uniform(8.2, 9.5, 6),
    }
)
nhom_toan_ly = pd.DataFrame(
    {
        "Toan": rng.uniform(8.2, 9.5, 6),
        "VatLy": rng.uniform(8.0, 9.4, 6),
        "HoaHoc": rng.uniform(5.2, 6.6, 6),
        "SinhHoc": rng.uniform(5.0, 6.5, 6),
    }
)
nhom_hoa_sinh = pd.DataFrame(
    {
        "Toan": rng.uniform(5.2, 6.6, 6),
        "VatLy": rng.uniform(5.0, 6.4, 6),
        "HoaHoc": rng.uniform(8.2, 9.5, 6),
        "SinhHoc": rng.uniform(8.3, 9.6, 6),
    }
)
nhom_trung_binh = pd.DataFrame(
    {
        "Toan": rng.uniform(4.2, 5.8, 6),
        "VatLy": rng.uniform(4.0, 5.7, 6),
        "HoaHoc": rng.uniform(4.3, 5.9, 6),
        "SinhHoc": rng.uniform(4.1, 5.8, 6),
    }
)

df = pd.concat([nhom_gioi, nhom_toan_ly, nhom_hoa_sinh, nhom_trung_binh], ignore_index=True)
df = df.round(2).sample(frac=1, random_state=42).reset_index(drop=True)
df.insert(0, "MaSV", [f"SV{i:02d}" for i in range(1, len(df) + 1)])

print("Bảng điểm mẫu (10 sinh viên đầu):")
print(df.head(10).to_string(index=False))

# 2. Chuẩn hóa và chạy phân cụm phân cấp 'ward'
mon_hoc = ["Toan", "VatLy", "HoaHoc", "SinhHoc"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[mon_hoc])

Z = linkage(X_scaled, method="ward")

# Vẽ dendrogram để tìm số lượng nhóm sinh viên
plt.figure(figsize=(11, 6))
dendrogram(Z, labels=df["MaSV"].tolist(), leaf_rotation=0, leaf_font_size=9)
plt.axhline(y=4.0, color="red", linestyle="--", label="Ngưỡng cắt chọn 4 nhóm")
plt.title("Dendrogram phân cụm sinh viên theo điểm 4 môn học")
plt.xlabel("Mã sinh viên")
plt.ylabel("Khoảng cách Ward")
plt.legend()
plt.tight_layout()
plt.show()

# 3. Phân cụm sinh viên theo dendrogram (4 nhóm) và hiển thị chi tiết từng nhóm
n_clusters = 4
df["Nhom"] = fcluster(Z, t=n_clusters, criterion="maxclust")

print("\nĐiểm trung bình các môn theo từng nhóm sinh viên:")
mean_scores = df.groupby("Nhom")[mon_hoc].mean().round(2)
print(mean_scores)

print("\nDanh sách sinh viên trong từng nhóm:")
for nhom_id, group in df.groupby("Nhom"):
    ds_sv = ", ".join(group["MaSV"].tolist())
    print(f"  Nhóm {nhom_id} ({len(group)} SV): {ds_sv}")

# Trực quan hóa: Heatmap điểm trung bình các môn + Scatter Toán-Lý vs Hóa-Sinh
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.heatmap(mean_scores, annot=True, fmt=".2f", cmap="YlGnBu", vmin=4, vmax=10, ax=axes[0])
axes[0].set_title("Điểm trung bình các môn theo từng nhóm")
axes[0].set_xlabel("Môn học")
axes[0].set_ylabel("Nhóm")

df["TB_ToanLy"] = (df["Toan"] + df["VatLy"]) / 2
df["TB_HoaSinh"] = (df["HoaHoc"] + df["SinhHoc"]) / 2

for nhom_id, group in df.groupby("Nhom"):
    axes[1].scatter(group["TB_ToanLy"], group["TB_HoaSinh"], s=80, label=f"Nhóm {nhom_id}")
    for _, row in group.iterrows():
        axes[1].annotate(row["MaSV"], (row["TB_ToanLy"] + 0.06, row["TB_HoaSinh"] + 0.04), fontsize=7)

axes[1].set_title("Phân bố các nhóm sinh viên (Toán-Lý vs Hóa-Sinh)")
axes[1].set_xlabel("Điểm trung bình Toán - Vật lý")
axes[1].set_ylabel("Điểm trung bình Hóa học - Sinh học")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
