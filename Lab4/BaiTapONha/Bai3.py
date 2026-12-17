# Bài 3. Phân cụm phân cấp trên dữ liệu hình ảnh
# Yêu cầu:
# 1. Chuyển mỗi hình ảnh thành vector đặc trưng (trung bình màu R, G, B, độ sáng, độ tương phản, độ sắc nét).
# 2. Sử dụng phân cụm phân cấp để nhóm các hình ảnh có đặc trưng tương tự.
# 3. Hiển thị dendrogram và chọn số cụm phù hợp.
# 4. Lưu lại kết quả phân cụm cho từng hình ảnh.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.preprocessing import StandardScaler

base_dir = Path(__file__).resolve().parent
img_dir = base_dir / "dataset" / "images"
output_csv = base_dir / "ket_qua_phan_cum_anh.csv"


def tao_bo_anh_mau(folder: Path):
    """Tạo 18 ảnh PNG mẫu (64x64) thuộc 3 phong cách thị giác nếu thư mục ảnh chưa tồn tại."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w]

    raw_images = []

    # 6 ảnh tông ấm sáng, chuyển màu mượt (độ sáng cao, sắc nét thấp)
    for _ in range(6):
        r = np.clip(215 + 0.4 * yy + rng.normal(0, 4, (h, w)), 0, 255)
        g = np.clip(145 + 0.6 * xx + rng.normal(0, 4, (h, w)), 0, 255)
        b = np.clip(65 + 0.3 * yy + rng.normal(0, 4, (h, w)), 0, 255)
        raw_images.append(np.stack([r, g, b], axis=-1).astype(np.uint8))

    # 6 ảnh tông lạnh xanh dương dịu (kênh B cao, độ sáng trung bình, sắc nét thấp)
    for _ in range(6):
        r = np.clip(35 + 0.3 * xx + rng.normal(0, 4, (h, w)), 0, 255)
        g = np.clip(105 + 0.5 * yy + rng.normal(0, 4, (h, w)), 0, 255)
        b = np.clip(185 + 0.6 * xx + rng.normal(0, 4, (h, w)), 0, 255)
        raw_images.append(np.stack([r, g, b], axis=-1).astype(np.uint8))

    # 6 ảnh họa tiết ô vuông tương phản mạnh (độ sắc nét Laplacian và độ tương phản rất cao)
    for i in range(6):
        block = 4 if i % 2 == 0 else 8
        checker = ((xx // block + yy // block) % 2).astype(float)
        base_val = checker * 225 + 15 + rng.normal(0, 5, (h, w))
        r = np.clip(base_val, 0, 255)
        g = np.clip(base_val * 0.95, 0, 255)
        b = np.clip(base_val * 0.90, 0, 255)
        raw_images.append(np.stack([r, g, b], axis=-1).astype(np.uint8))

    # Trộn thứ tự để lưu tên trung lập img_01.png .. img_18.png
    perm = rng.permutation(len(raw_images))
    for idx, orig_idx in enumerate(perm, start=1):
        Image.fromarray(raw_images[orig_idx]).save(folder / f"img_{idx:02d}.png")


def trich_xuat_dac_trung(image_path: Path) -> dict:
    """Chuyển 1 ảnh RGB thành vector đặc trưng số: màu trung bình, độ sáng, tương phản, độ sắc nét."""
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float64)

    mean_r = arr[:, :, 0].mean()
    mean_g = arr[:, :, 1].mean()
    mean_b = arr[:, :, 2].mean()

    # Ảnh mức xám để tính độ sáng, độ tương phản và độ sắc nét (phương sai Laplacian)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    brightness = gray.mean()
    contrast = gray.std()

    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = laplacian.var()

    return {
        "TenAnh": image_path.name,
        "Mean_R": round(mean_r, 2),
        "Mean_G": round(mean_g, 2),
        "Mean_B": round(mean_b, 2),
        "DoSang": round(brightness, 2),
        "TuongPhan": round(contrast, 2),
        "DoSacNet": round(sharpness, 2),
    }


# 1. Tạo ảnh mẫu nếu chưa có và trích xuất vector đặc trưng cho từng ảnh
if not img_dir.exists() or len(list(img_dir.glob("*.png"))) == 0:
    tao_bo_anh_mau(img_dir)

image_paths = sorted(img_dir.glob("*.png"))
df = pd.DataFrame([trich_xuat_dac_trung(p) for p in image_paths])

print(f"Đã trích xuất vector đặc trưng cho {len(df)} ảnh trong {img_dir.relative_to(base_dir)}:")
print(df.head(8).to_string(index=False))

# 2. Chuẩn hóa đặc trưng và chạy phân cụm phân cấp
features = ["Mean_R", "Mean_G", "Mean_B", "DoSang", "TuongPhan", "DoSacNet"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

Z = linkage(X_scaled, method="ward")

# 3. Hiển thị dendrogram và chọn 3 cụm
plt.figure(figsize=(11, 6))
dendrogram(Z, labels=df["TenAnh"].tolist(), leaf_rotation=45, leaf_font_size=9)
plt.axhline(y=5.0, color="red", linestyle="--", label="Ngưỡng cắt chọn 3 cụm")
plt.title("Dendrogram phân cụm phân cấp hình ảnh theo đặc trưng màu sắc và độ sắc nét")
plt.xlabel("Tên file ảnh")
plt.ylabel("Khoảng cách Ward")
plt.legend()
plt.tight_layout()
plt.show()

n_clusters = 3
df["Cum"] = fcluster(Z, t=n_clusters, criterion="maxclust")

print("\nĐặc trưng trung bình của từng cụm ảnh:")
print(df.groupby("Cum")[features].mean().round(2))

print("\nDanh sách ảnh trong từng cụm:")
for cum_id, group in df.groupby("Cum"):
    names = ", ".join(group["TenAnh"].tolist())
    print(f"  Cụm {cum_id} ({len(group)} ảnh): {names}")

# 4. Lưu kết quả phân cụm cho từng hình ảnh ra file CSV
df.to_csv(output_csv, index=False)
print(f"\nĐã lưu kết quả phân cụm ảnh vào: {output_csv.name}")

# Trực quan hóa lưới ảnh thu nhỏ gom theo từng cụm
fig, axes = plt.subplots(n_clusters, 6, figsize=(11, 5.5))
for row_idx, (cum_id, group) in enumerate(df.groupby("Cum")):
    img_names = group["TenAnh"].tolist()
    for col_idx in range(6):
        ax = axes[row_idx, col_idx]
        if col_idx < len(img_names):
            im = Image.open(img_dir / img_names[col_idx])
            ax.imshow(im)
            ax.set_title(img_names[col_idx], fontsize=8)
        ax.axis("off")
    axes[row_idx, 0].set_ylabel(f"Cụm {cum_id}", fontsize=10)

plt.suptitle("Hình ảnh được gom nhóm theo kết quả phân cụm phân cấp", fontsize=13)
plt.tight_layout()
plt.show()
