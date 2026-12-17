# Bài 3. Phân cụm phân cấp các thành phố dựa trên các chỉ số kinh tế - xã hội
# Các chỉ số: GDP bình quân đầu người (USD), Mức sống (thang 100), Tỷ lệ thất nghiệp (%), Mức độ phát triển giáo dục (thang 100)

import matplotlib.pyplot as plt
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.preprocessing import StandardScaler

# 1. Tạo dữ liệu kinh tế - xã hội mẫu của 18 thành phố
cities_data = [
    # Nhóm đô thị phát triển cao
    {"ThanhPho": "Zurich", "GDP_USD": 88000, "MucSong": 92, "ThatNghiep": 2.4, "GiaoDuc": 94},
    {"ThanhPho": "Singapore", "GDP_USD": 79000, "MucSong": 90, "ThatNghiep": 2.1, "GiaoDuc": 95},
    {"ThanhPho": "Sydney", "GDP_USD": 67000, "MucSong": 88, "ThatNghiep": 3.6, "GiaoDuc": 91},
    {"ThanhPho": "Tokyo", "GDP_USD": 54000, "MucSong": 86, "ThatNghiep": 2.5, "GiaoDuc": 93},
    {"ThanhPho": "Seoul", "GDP_USD": 48000, "MucSong": 84, "ThatNghiep": 2.8, "GiaoDuc": 92},
    # Nhóm thành phố phát triển khá / trung tâm kinh tế khu vực
    {"ThanhPho": "Kuala Lumpur", "GDP_USD": 26000, "MucSong": 72, "ThatNghiep": 3.5, "GiaoDuc": 78},
    {"ThanhPho": "Bangkok", "GDP_USD": 21000, "MucSong": 69, "ThatNghiep": 2.9, "GiaoDuc": 75},
    {"ThanhPho": "TP.HCM", "GDP_USD": 16500, "MucSong": 67, "ThatNghiep": 3.1, "GiaoDuc": 77},
    {"ThanhPho": "Ha Noi", "GDP_USD": 15800, "MucSong": 66, "ThatNghiep": 2.7, "GiaoDuc": 79},
    {"ThanhPho": "Da Nang", "GDP_USD": 14200, "MucSong": 68, "ThatNghiep": 3.2, "GiaoDuc": 76},
    {"ThanhPho": "Hai Phong", "GDP_USD": 13500, "MucSong": 64, "ThatNghiep": 3.0, "GiaoDuc": 74},
    {"ThanhPho": "Binh Duong", "GDP_USD": 14800, "MucSong": 65, "ThatNghiep": 2.6, "GiaoDuc": 73},
    # Nhóm thành phố đang phát triển / quy mô nhỏ hơn
    {"ThanhPho": "Can Tho", "GDP_USD": 7800, "MucSong": 54, "ThatNghiep": 4.8, "GiaoDuc": 65},
    {"ThanhPho": "Hue", "GDP_USD": 6900, "MucSong": 53, "ThatNghiep": 5.1, "GiaoDuc": 67},
    {"ThanhPho": "Vinh", "GDP_USD": 6400, "MucSong": 51, "ThatNghiep": 5.4, "GiaoDuc": 64},
    {"ThanhPho": "Jakarta", "GDP_USD": 11200, "MucSong": 55, "ThatNghiep": 5.8, "GiaoDuc": 66},
    {"ThanhPho": "Manila", "GDP_USD": 9800, "MucSong": 52, "ThatNghiep": 6.1, "GiaoDuc": 65},
    {"ThanhPho": "Phnom Penh", "GDP_USD": 5600, "MucSong": 47, "ThatNghiep": 6.4, "GiaoDuc": 58},
]

df = pd.DataFrame(cities_data)
print("Dữ liệu kinh tế - xã hội của 18 thành phố:")
print(df.to_string(index=False))

# 2. Chuẩn hóa dữ liệu trước khi phân cụm phân cấp
features = ["GDP_USD", "MucSong", "ThatNghiep", "GiaoDuc"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

Z = linkage(X_scaled, method="ward")

# Vẽ dendrogram để xác định số cụm thích hợp
plt.figure(figsize=(12, 6))
dendrogram(Z, labels=df["ThanhPho"].tolist(), leaf_rotation=45, leaf_font_size=9)
plt.axhline(y=4.0, color="red", linestyle="--", label="Ngưỡng cắt chọn 3 cụm")
plt.title("Dendrogram phân cụm các thành phố theo chỉ số kinh tế - xã hội")
plt.xlabel("Thành phố")
plt.ylabel("Khoảng cách Ward")
plt.legend()
plt.tight_layout()
plt.show()

# 3. Cắt dendrogram thành 3 cụm và hiển thị các thành phố cùng cụm
n_clusters = 3
df["Cum"] = fcluster(Z, t=n_clusters, criterion="maxclust")

print("\nChỉ số trung bình theo từng cụm thành phố:")
print(df.groupby("Cum")[features].mean().round(2))

print("\nCác thành phố thuộc cùng một cụm:")
for cum_id, group in df.groupby("Cum"):
    names = ", ".join(group["ThanhPho"].tolist())
    print(f"  Cụm {cum_id} ({len(group)} thành phố): {names}")

# Trực quan hóa kết quả phân cụm
plt.figure(figsize=(9, 6))
for cum_id, group in df.groupby("Cum"):
    plt.scatter(group["GDP_USD"], group["MucSong"], s=90, label=f"Cụm {cum_id}")
    for _, row in group.iterrows():
        plt.annotate(row["ThanhPho"], (row["GDP_USD"] + 900, row["MucSong"] + 0.4), fontsize=8)

plt.title("Phân cụm các thành phố (GDP bình quân vs Mức sống)")
plt.xlabel("GDP bình quân đầu người (USD)")
plt.ylabel("Chỉ số mức sống (thang 100)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
