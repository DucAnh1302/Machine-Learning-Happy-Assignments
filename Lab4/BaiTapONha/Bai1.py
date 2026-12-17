# Bài 1. Phân cụm khách hàng cho chiến lược tiếp thị (Phân cụm phân cấp)
# Thuộc tính: Số lần mua hàng/tháng, Chi tiêu trung bình/giao dịch, Loại sản phẩm yêu thích

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.preprocessing import StandardScaler

# 1. Tạo dữ liệu khách hàng tiếp thị (lưu CSV nếu chưa có) rồi tải lại
data_dir = Path(__file__).resolve().parent / "dataset"
csv_path = data_dir / "khach_hang_tiep_thi.csv"

if not csv_path.exists():
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    g1 = pd.DataFrame(
        {
            "SoLanMua_Thang": rng.integers(1, 3, size=15),
            "ChiTieuTB_NghinVND": rng.integers(4500, 8200, size=15),
            "LoaiSPYeuThich": ["DienTu"] * 15,
        }
    )
    g2 = pd.DataFrame(
        {
            "SoLanMua_Thang": rng.integers(6, 11, size=15),
            "ChiTieuTB_NghinVND": rng.integers(550, 1200, size=15),
            "LoaiSPYeuThich": ["ThoiTrang"] * 15,
        }
    )
    g3 = pd.DataFrame(
        {
            "SoLanMua_Thang": rng.integers(3, 6, size=15),
            "ChiTieuTB_NghinVND": rng.integers(1500, 2900, size=15),
            "LoaiSPYeuThich": ["GiaDung"] * 15,
        }
    )
    g4 = pd.DataFrame(
        {
            "SoLanMua_Thang": rng.integers(5, 9, size=15),
            "ChiTieuTB_NghinVND": rng.integers(900, 1700, size=15),
            "LoaiSPYeuThich": ["MyPham"] * 15,
        }
    )

    df_init = pd.concat([g1, g2, g3, g4], ignore_index=True)
    df_init = df_init.sample(frac=1, random_state=42).reset_index(drop=True)
    df_init.insert(0, "MaKH", [f"KH{i:02d}" for i in range(1, len(df_init) + 1)])
    df_init.to_csv(csv_path, index=False)

df = pd.read_csv(csv_path)
print(f"Đã tải dữ liệu từ {csv_path.name} ({len(df)} khách hàng):")
print(df.head(8).to_string(index=False))

# 2. Mã hóa thuộc tính phân loại (One-Hot Encoding) và chuẩn hóa
X_encoded = pd.get_dummies(
    df[["SoLanMua_Thang", "ChiTieuTB_NghinVND", "LoaiSPYeuThich"]],
    columns=["LoaiSPYeuThich"],
    dtype=float,
)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

# 3. Xây dựng cây phân cụm phân cấp (Ward) và vẽ dendrogram
Z = linkage(X_scaled, method="ward")

plt.figure(figsize=(13, 6))
dendrogram(Z, labels=df["MaKH"].tolist(), leaf_rotation=90, leaf_font_size=8)
plt.axhline(y=7.0, color="red", linestyle="--", label="Ngưỡng cắt chọn 4 cụm")
plt.title("Dendrogram phân cụm khách hàng cho chiến lược tiếp thị")
plt.xlabel("Mã khách hàng")
plt.ylabel("Khoảng cách Ward")
plt.legend()
plt.tight_layout()
plt.show()

# 4. Chọn 4 cụm theo dendrogram và phân tích hành vi từng cụm
n_clusters = 4
df["Cum"] = fcluster(Z, t=n_clusters, criterion="maxclust")

print("\nThống kê hành vi mua sắm theo từng cụm:")
summary = df.groupby("Cum").agg(
    SoKH=("MaKH", "count"),
    SoLanMua_TB=("SoLanMua_Thang", "mean"),
    ChiTieuTB_Nghin=("ChiTieuTB_NghinVND", "mean"),
    SP_PhoBien=("LoaiSPYeuThich", lambda s: s.mode().iloc[0]),
).round(2)
print(summary)

# Đề xuất chiến lược tiếp thị cho từng nhóm
print("\nGợi ý chiến lược tiếp thị theo từng phân khúc:")
goi_y_map = {
    "DienTu": "Tần suất mua ít nhưng giá trị mỗi đơn cao -> ưu tiên trả góp 0%, bảo hành mở rộng và chăm sóc hậu mãi.",
    "ThoiTrang": "Mua rất đều mỗi tháng, giá trị đơn nhỏ -> chạy chương trình tích điểm thành viên, combo và ưu đãi theo mùa.",
    "GiaDung": "Mua định kỳ với mức chi trung bình khá -> gợi ý sản phẩm theo combo gia đình và voucher cho đơn từ 2 triệu.",
    "MyPham": "Mua lặp lại thường xuyên -> triển khai nhắc mua định kỳ (refill), mẫu dùng thử dòng mới và ưu đãi khách quen.",
}
for cum_id, row in summary.iterrows():
    sp = row["SP_PhoBien"]
    print(
        f"- Cụm {cum_id} ({int(row['SoKH'])} KH | {row['SoLanMua_TB']} lần/tháng | "
        f"{row['ChiTieuTB_Nghin']:.0f}k/đơn | Ưa thích: {sp}):"
    )
    print(f"  {goi_y_map.get(sp, 'Theo dõi thêm hành vi để thiết kế ưu đãi riêng.')}")

# 5. Trực quan hóa các cụm theo Tần suất mua và Chi tiêu trung bình
plt.figure(figsize=(9, 6))
for cum_id, group in df.groupby("Cum"):
    sp = group["LoaiSPYeuThich"].mode().iloc[0]
    plt.scatter(
        group["SoLanMua_Thang"],
        group["ChiTieuTB_NghinVND"],
        s=70,
        alpha=0.85,
        edgecolor="k",
        label=f"Cụm {cum_id} ({sp})",
    )

plt.title("Phân khúc khách hàng theo tần suất mua và chi tiêu mỗi giao dịch")
plt.xlabel("Số lần mua hàng trong tháng")
plt.ylabel("Chi tiêu trung bình mỗi giao dịch (Nghìn VND)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
