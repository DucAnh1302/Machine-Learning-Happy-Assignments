# Bài tập ở nhà Lab 4 (Hierarchical Clustering và K-Means)

## Bài 1. Phân cụm khách hàng cho chiến lược tiếp thị

Mô tả: Dữ liệu khách hàng gồm số lần mua hàng trong tháng, số tiền chi tiêu trung bình mỗi giao dịch và loại sản phẩm yêu thích (`DienTu`, `ThoiTrang`, `GiaDung`, `MyPham`).

Yêu cầu:
1. Thực hiện phân cụm khách hàng dựa trên các thuộc tính trên để hỗ trợ chiến lược tiếp thị.
2. Xây dựng dendrogram và chọn số cụm phù hợp.
3. Phân tích các cụm để tìm ra những nhóm khách hàng có hành vi mua sắm tương đồng.

Bài làm:
- Dữ liệu mẫu 60 khách hàng được lưu tại `dataset/khach_hang_tiep_thi.csv`. Do cột `LoaiSPYeuThich` là dạng chữ nên ta mã hóa One-Hot bằng `pd.get_dummies`, chuẩn hóa bằng `StandardScaler` rồi chạy phân cụm phân cấp `ward`.
- Code làm: [Bài 1](./Bai1.py)

Kết quả (cắt dendrogram chọn 4 cụm):

```text
Thống kê hành vi mua sắm theo từng cụm:
     SoKH  SoLanMua_TB  ChiTieuTB_Nghin SP_PhoBien
Cum
1      15         1.60          6556.13     DienTu
2      15         4.13          2244.07    GiaDung
3      15         6.67          1277.73     MyPham
4      15         7.87           905.60  ThoiTrang
```

Nhận xét và gợi ý tiếp thị:
- Cụm 1 (nhóm Điện tử) mua thưa (trung bình 1.6 lần/tháng) nhưng giá trị đơn cao nhất (khoảng 6.56 triệu/đơn), hợp với chương trình trả góp 0% và bảo hành mở rộng.
- Cụm 2 (nhóm Gia dụng) mua ở mức đều (4.13 lần/tháng, khoảng 2.24 triệu/đơn), có thể bán kèm combo gia đình hoặc voucher cho đơn trên 2 triệu.
- Cụm 3 (nhóm Mỹ phẩm) và cụm 4 (nhóm Thời trang) mua lặp lại nhiều lần mỗi tháng (6.7 đến 7.9 lần) với giá trị đơn vừa phải, thích hợp chạy thẻ tích điểm, nhắc mua lại theo chu kỳ và ưu đãi theo mùa.

## Bài 2. Phân cụm văn bản với phân cụm phân cấp

Mô tả: Tập dữ liệu gồm nhiều đoạn văn bản ngắn thuộc các chủ đề khác nhau.

Yêu cầu:
1. Dùng TF-IDF chuyển các đoạn văn bản thành vector số.
2. Chạy phân cụm phân cấp trên các vector này và vẽ dendrogram.
3. Tạo các nhóm văn bản dựa trên dendrogram.

Bài làm:
- Ta tạo 20 đoạn tin ngắn tiếng Việt gồm 4 chủ đề (thể thao, công nghệ, kinh tế, sức khỏe), mã hóa bằng `TfidfVectorizer(ngram_range=(1, 2))` thu được ma trận `20 x 600` rồi chạy `linkage(..., method='ward')`.
- Code làm: [Bài 2](./Bai2.py)

Kết quả (cắt dendrogram chọn 4 cụm):

```text
Tổng số văn bản: 20
Kích thước ma trận TF-IDF: (20, 600) (600 đặc trưng từ vựng)

Cụm 1 (5 văn bản) | Từ khóa nổi bật: giải, bóng, kết giải, đội, đá, bóng đá
  VB02, VB06, VB10, VB14, VB18 (nhóm Thể thao / Bóng đá)

Cụm 2 (5 văn bản) | Từ khóa nổi bật: máy, nhân, mô, mô hình, phần, phần mềm
  VB01, VB05, VB09, VB13, VB17 (nhóm Công nghệ / AI / Phần mềm)

Cụm 3 (5 văn bản) | Từ khóa nổi bật: doanh, sản, vay, lạm, lạm phát, cổ
  VB03, VB07, VB11, VB15, VB19 (nhóm Kinh tế / Tài chính)

Cụm 4 (5 văn bản) | Từ khóa nổi bật: đường, dinh, dinh dưỡng, dưỡng, độ, chế
  VB04, VB08, VB12, VB16, VB20 (nhóm Sức khỏe / Dinh dưỡng)
```

Nhận xét: Cả 20 văn bản đều gom đúng về 4 nhóm chủ đề ban đầu mà không cần nhãn huấn luyện. Việc thêm `ngram_range=(1, 2)` giúp bắt tốt các từ ghép tiếng Việt như "bóng đá", "phần mềm", "lạm phát", "dinh dưỡng".

## Bài 3. Phân cụm phân cấp trên dữ liệu hình ảnh

Mô tả: Biểu diễn mỗi hình ảnh thành vector đặc trưng số (trung bình màu RGB, độ sáng, độ tương phản, độ sắc nét) rồi dùng phân cụm phân cấp gom các ảnh giống nhau.

Yêu cầu:
1. Chuyển mỗi hình ảnh thành vector đặc trưng.
2. Phân cụm phân cấp và hiển thị dendrogram.
3. Chọn số cụm phù hợp và lưu kết quả phân cụm cho từng hình ảnh.

Bài làm:
- Ta tạo 18 ảnh PNG mẫu kích thước 64x64 lưu tại `dataset/images/` (tên trung lập `img_01.png` đến `img_18.png`), trích xuất 6 đặc trưng `Mean_R`, `Mean_G`, `Mean_B`, `DoSang`, `TuongPhan` và `DoSacNet` (tính theo phương sai bộ lọc Laplacian 2D). Sau khi chuẩn hóa và phân cụm `ward`, kết quả từng ảnh được ghi ra file `ket_qua_phan_cum_anh.csv`.
- Code làm: [Bài 3](./Bai3.py)

Kết quả (cắt dendrogram chọn 3 cụm):

```text
Đặc trưng trung bình của từng cụm ảnh:
     Mean_R  Mean_G  Mean_B  DoSang  TuongPhan  DoSacNet
Cum
1    227.09  163.44   73.90  172.26       7.63    142.66
2     43.96  120.20  203.38  106.88       6.74    146.90
3    127.04  120.67  114.30  121.85     108.08  46824.71

Danh sách ảnh trong từng cụm:
  Cụm 1 (6 ảnh): img_01.png, img_04.png, img_10.png, img_11.png, img_16.png, img_18.png
  Cụm 2 (6 ảnh): img_03.png, img_08.png, img_12.png, img_13.png, img_15.png, img_17.png
  Cụm 3 (6 ảnh): img_02.png, img_05.png, img_06.png, img_07.png, img_09.png, img_14.png

Đã lưu kết quả phân cụm ảnh vào: ket_qua_phan_cum_anh.csv
```

Nhận xét: Thuật toán tách rõ 3 nhóm ảnh: cụm 1 là nhóm ảnh tông ấm sáng mịn (`Mean_R` cao, độ sắc nét thấp), cụm 2 là nhóm ảnh tông xanh lạnh dịu (`Mean_B` cao), còn cụm 3 gom trọn 6 ảnh họa tiết ô vuông có độ tương phản (108.08) và độ sắc nét Laplacian (46,824.71) lớn hơn hẳn hai nhóm còn lại.

## Bài 4. Phân cụm dữ liệu Iris với K-Means

Mô tả: Dùng tập dữ liệu Iris từ `sklearn.datasets` (150 mẫu, 4 đặc trưng cánh hoa và đài hoa).

Yêu cầu:
1. Áp dụng K-Means để phân cụm các loài hoa.
2. So sánh kết quả phân cụm với nhãn loài thực tế để đánh giá độ chính xác.
3. Trực quan hóa kết quả phân cụm và nhãn thực tế.

Bài làm:
- Vì K-Means đánh số cụm (0, 1, 2) không theo thứ tự nhãn gốc, ta dùng `scipy.optimize.linear_sum_assignment` để ánh xạ nhãn cụm sang đúng tên loài trước khi tính `Accuracy` và `Confusion Matrix`, đồng thời tính thêm chỉ số `Adjusted Rand Index (ARI)` và so sánh giữa dữ liệu gốc với dữ liệu sau `StandardScaler`.
- Code làm: [Bài 4](./Bai4.py)

Kết quả:

```text
Kiểm tra Elbow (dữ liệu gốc Iris):
  K =  1 | SSE = 681.37 | Silhouette = N/A
  K =  2 | SSE = 152.35 | Silhouette = 0.6810
  K =  3 | SSE =  78.85 | Silhouette = 0.5528
  K =  4 | SSE =  57.23 | Silhouette = 0.4981
  K =  5 | SSE =  46.46 | Silhouette = 0.4912

SO SÁNH K-MEANS (K = 3) TRƯỚC VÀ SAU CHUẨN HÓA TRÊN IRIS
Dữ liệu gốc (chưa scale): Accuracy = 89.33% | ARI = 0.7302
Sau StandardScaler:       Accuracy = 83.33% | ARI = 0.6201

Ma trận nhầm lẫn (K-Means dữ liệu gốc vs Nhãn thực tế):
[[50  0  0]
 [ 0 48  2]
 [ 0 14 36]]
```

Nhận xét:
- Trên đồ thị Elbow, độ giảm SSE chậm lại rõ từ `K = 3`, khớp với 3 loài hoa thực tế.
- K-Means tách đúng 50/50 mẫu `setosa`, sai lệch nằm hoàn toàn ở vùng giao nhau giữa `versicolor` và `virginica` (14 mẫu `virginica` bị gán sang `versicolor` và 2 mẫu ngược lại).
- Ở tập Iris, chạy trên dữ liệu gốc đạt 89.33%, cao hơn bản đã chuẩn hóa `StandardScaler` (83.33%) vì cả 4 cột vốn cùng đơn vị cm, trong khi `petal length` và `petal width` có biên độ lớn hơn và phân tách loài tốt hơn `sepal width`; chuẩn hóa làm tăng trọng số của `sepal width` nên phần ranh giới giữa `versicolor` và `virginica` bị lẫn nhiều hơn.
