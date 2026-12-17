# Bài 2. Phân cụm văn bản với phân cụm phân cấp (TF-IDF + Hierarchical Clustering)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Tập dữ liệu mẫu gồm 20 đoạn tin ngắn thuộc 4 chủ đề (Công nghệ, Thể thao, Kinh tế, Sức khỏe)
documents = [
    ("VB01", "Mô hình trí tuệ nhân tạo mới giúp lập trình viên tự động kiểm tra lỗi mã nguồn phần mềm nhanh hơn."),
    ("VB02", "Đội tuyển bóng đá quốc gia tập luyện chiến thuật tấn công biên trước trận chung kết giải khu vực."),
    ("VB03", "Ngân hàng trung ương giữ nguyên lãi suất điều hành nhằm ổn định tỷ giá và kiểm soát lạm phát."),
    ("VB04", "Bác sĩ khuyến cáo bổ sung rau xanh, uống đủ nước và tập thể dục đều đặn để bảo vệ tim mạch."),
    ("VB05", "Hãng bán dẫn ra mắt chip xử lý thế hệ mới tối ưu cho huấn luyện mạng nơ-ron và học máy."),
    ("VB06", "Tiền đạo chủ lực ghi cú đúp bàn thắng trong hiệp hai giúp câu lạc bộ giành chức vô địch giải bóng đá."),
    ("VB07", "Thị trường chứng khoán tăng điểm mạnh nhờ dòng tiền đầu tư đổ vào nhóm cổ phiếu ngân hàng và bất động sản."),
    ("VB08", "Giấc ngủ sâu đủ bảy tiếng mỗi đêm giúp hệ miễn dịch phục hồi tốt và giảm nguy cơ bệnh tim mạch."),
    ("VB09", "Nền tảng điện toán đám mây cập nhật công cụ triển khai mô hình trí tuệ nhân tạo cho doanh nghiệp phần mềm."),
    ("VB10", "Huấn luyện viên điều chỉnh đội hình thi đấu và chiến thuật phòng ngự phản công ở vòng bán kết giải bóng đá."),
    ("VB11", "Xuất khẩu nông sản tăng trưởng mạnh thúc đẩy doanh thu thương mại và giúp cân bằng tỷ giá ngoại tệ."),
    ("VB12", "Chế độ dinh dưỡng ít đường, giàu chất xơ giúp kiểm soát đường huyết và phòng ngừa tiểu đường."),
    ("VB13", "Các kỹ sư phần mềm ứng dụng học máy để phân tích nhật ký máy chủ và phát hiện sớm lỗi hệ thống."),
    ("VB14", "Giải chạy marathon và các môn thể thao ngoài trời thu hút hàng nghìn vận động viên thi đấu cuối tuần."),
    ("VB15", "Lãi suất cho vay giảm nhẹ tạo điều kiện cho doanh nghiệp vay vốn đầu tư mở rộng sản xuất kinh doanh."),
    ("VB16", "Bệnh viện triển khai chương trình khám sàng lọc huyết áp và tư vấn dinh dưỡng miễn phí cho người cao tuổi."),
    ("VB17", "Thư viện mã nguồn mở hỗ trợ huấn luyện mô hình ngôn ngữ lớn trên card đồ họa cá nhân hiệu quả hơn."),
    ("VB18", "Thủ môn xuất sắc cản phá hai quả phạt đền giúp đội bóng giành vé vào chung kết giải vô địch."),
    ("VB19", "Chỉ số cổ phiếu trên sàn chứng khoán biến động theo báo cáo lạm phát và kết quả kinh doanh quý."),
    ("VB20", "Tập thể dục buổi sáng kết hợp chế độ dinh dưỡng cân bằng giúp cải thiện sức khỏe và giảm căng thẳng."),
]

df = pd.DataFrame(documents, columns=["MaVB", "NoiDung"])
print(f"Tổng số văn bản: {len(df)}")

# 2. Chuyển văn bản thành vector số bằng TF-IDF
stop_words_vn = [
    "và", "của", "cho", "các", "trong", "với", "nhờ", "để", "giúp", "trên",
    "mỗi", "hơn", "theo", "tại", "khi", "một", "những", "này", "được", "là",
]
vectorizer = TfidfVectorizer(stop_words=stop_words_vn, ngram_range=(1, 2))
X_tfidf = vectorizer.fit_transform(df["NoiDung"])
feature_names = np.array(vectorizer.get_feature_names_out())

print(f"Kích thước ma trận TF-IDF: {X_tfidf.shape} ({X_tfidf.shape[1]} đặc trưng từ vựng)")

# 3. Thực hiện phân cụm phân cấp trên các vector TF-IDF
Z = linkage(X_tfidf.toarray(), method="ward")

# Tạo nhãn ngắn hiển thị trên dendrogram
labels_short = [f"{row.MaVB}: {row.NoiDung[:42]}..." for row in df.itertuples()]

plt.figure(figsize=(12, 8))
dendrogram(Z, labels=labels_short, orientation="right", leaf_font_size=9)
plt.axvline(x=1.55, color="red", linestyle="--", label="Ngưỡng cắt chọn 4 cụm")
plt.title("Dendrogram phân cụm phân cấp văn bản (TF-IDF + Ward)")
plt.xlabel("Khoảng cách Ward")
plt.legend()
plt.tight_layout()
plt.show()

# 4. Tạo các nhóm văn bản dựa trên dendrogram (4 cụm) và trích xuất từ khóa nổi bật
n_clusters = 4
df["Cum"] = fcluster(Z, t=n_clusters, criterion="maxclust")
X_dense = X_tfidf.toarray()

print("\nKết quả phân nhóm văn bản:")
for cum_id, group in df.groupby("Cum"):
    idx = group.index.to_numpy()
    mean_tfidf = X_dense[idx].mean(axis=0)
    top_idx = mean_tfidf.argsort()[::-1][:6]
    top_terms = ", ".join(feature_names[top_idx])

    print(f"\n--- Cụm {cum_id} ({len(group)} văn bản) | Từ khóa nổi bật: {top_terms} ---")
    for row in group.itertuples():
        print(f"  {row.MaVB}: {row.NoiDung}")
