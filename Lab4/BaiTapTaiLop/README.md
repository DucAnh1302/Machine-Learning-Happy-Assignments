# Bài tập mẫu Lab 4 (Hierarchical Clustering và K-Means)

## 1. Hierarchical Clustering (Phân cụm phân cấp)

Phân cụm phân cấp thuộc nhóm học không giám sát, gom các điểm dữ liệu thành cây phân cấp (dendrogram) mà không cần chốt trước số cụm từ đầu. Trong thực tế hướng tăng dần (Agglomerative, đi từ từng điểm riêng lẻ gộp dần lên) hay được dùng nhất với các cách đo khoảng cách cụm như Single, Complete, Average, Centroid và Ward.

### Bài tập mẫu 1: Vẽ dendrogram với `make_blobs`

Tạo 15 điểm mẫu gồm 3 cụm bằng `make_blobs`, tính ma trận liên kết `linkage(X, method='ward')` rồi vẽ cây dendrogram.

Code làm: [Bài tập mẫu 1](./BaiTapMau1.py)

Kết quả:

```text
Kích thước dữ liệu mẫu: (15, 2)
Ma trận liên kết Z (5 bước gộp cuối):
[[ 2.    22.     2.655  5.   ]
 [ 0.    23.     3.258  5.   ]
 [16.    21.     3.322  5.   ]
 [24.    25.    22.725 10.   ]
 [26.    27.    37.382 15.   ]]
```

Nhận xét: Khoảng cách gộp nhảy vọt từ 3.32 lên 22.73 ở hai bước cuối, cho thấy dữ liệu tách khá rõ thành 3 cụm (mỗi cụm 5 mẫu).

### Bài tập mẫu 2: Phân cụm phân cấp theo Tuổi và Lương

Tạo 20 mẫu dữ liệu giả định gồm `Age` (25 đến 60) và `Salary` (50,000 đến 150,000), chạy `linkage(data, method='ward')` và cắt cây tại ngưỡng `max_distance = 70000` bằng `fcluster`.

Code làm: [Bài tập mẫu 2](./BaiTapMau2.py)

Kết quả:

```text
Số lượng mẫu trong từng cụm (max_distance = 70000):
Cluster
1     8
2    12
```

Nhận xét: Vì `Salary` có biên độ hàng chục nghìn còn `Age` chỉ vài chục và bài mẫu chưa chuẩn hóa dữ liệu, kết quả phân cụm chủ yếu bị chi phối bởi cột Lương (cụm 1 gồm các mẫu lương dưới khoảng 92,000 và cụm 2 từ 106,000 trở lên). Sang các bài tập bên dưới ta chuẩn hóa bằng `StandardScaler` trước khi tính khoảng cách.

## 2. K-Means Clustering và phương pháp Elbow

K-Means chia dữ liệu thành `K` cụm dựa trên khoảng cách Euclidean từ mỗi điểm tới tâm cụm (centroid), lặp lại bước gán cụm và cập nhật tâm đến khi hội tụ. Để chọn `K` hợp lý, phương pháp Elbow theo dõi tổng bình phương sai số (SSE / `inertia_`) theo từng giá trị `K` và lấy điểm mà tốc độ giảm SSE bắt đầu chững lại.

### Bài tập mẫu 3: K-Means 2D và biểu đồ Elbow

Tạo 300 điểm dữ liệu 2D gồm 4 cụm bằng `make_blobs`, chạy K-Means với `K = 3` như code mẫu rồi quét `K = 1..10` để vẽ biểu đồ Elbow.

Code làm: [Bài tập mẫu 3](./BaiTapMau3.py)

Kết quả:

```text
SSE (inertia) với K = 3: 546.89

Bảng giá trị SSE theo K (phương pháp Elbow):
  K =  1 | SSE =  2812.14
  K =  2 | SSE =  1190.78
  K =  3 | SSE =   546.89
  K =  4 | SSE =   212.01
  K =  5 | SSE =   188.77
  K =  6 | SSE =   170.73
  K =  7 | SSE =   154.89
  K =  8 | SSE =   137.53
  K =  9 | SSE =   123.76
  K = 10 | SSE =   112.41
```

Nhận xét: SSE giảm mạnh từ 2812.14 xuống 212.01 tại `K = 4`, từ `K = 5` trở đi giảm rất chậm (chỉ khoảng 15 đến 23 mỗi bước), nên điểm khuỷu tay nằm ở `K = 4`, đúng với số cụm gốc của dữ liệu.

# Bài tập tại lớp

## Bài 1. Phân cụm phân cấp với dữ liệu khách hàng

Yêu cầu: Tải dữ liệu khách hàng (Tuổi, Thu nhập hàng năm, Điểm tín dụng) từ CSV hoặc tự tạo, chạy phân cụm phân cấp, vẽ dendrogram, chọn số cụm thích hợp và trực quan hóa.

Bài làm:
- Dữ liệu 60 khách hàng lưu tại `dataset/khach_hang_bai1.csv`, chuẩn hóa bằng `StandardScaler` trước khi phân cụm `ward`.
- Code làm: [Bài 1](./Bai1.py)

Kết quả (cắt dendrogram chọn 3 cụm):

```text
Giá trị trung bình các thuộc tính theo từng cụm (mỗi cụm 20 khách hàng):
      Tuoi  ThuNhap_TrieuVND  DiemTinDung
Cum
1    26.20            182.50       581.15
2    40.05            430.15       723.30
3    53.50            803.95       813.45
```

Nhận xét: Ba cụm tách rõ theo độ tuổi và năng lực tài chính, từ nhóm khách hàng trẻ thu nhập khoảng 182 triệu/năm (điểm tín dụng 581) đến nhóm trung niên ổn định (430 triệu/năm) và nhóm thu nhập cao trên 800 triệu/năm (điểm tín dụng 813).

## Bài 2. Phân cụm phân cấp sinh viên dựa trên điểm số môn học

Yêu cầu: Phân cụm sinh viên theo điểm 4 môn Toán, Vật lý, Hóa học, Sinh học, vẽ dendrogram để tìm số nhóm rồi hiển thị các nhóm sinh viên.

Code làm: [Bài 2](./Bai2.py)

Kết quả (24 sinh viên, cắt dendrogram chọn 4 nhóm):

```text
Điểm trung bình các môn theo từng nhóm sinh viên:
      Toan  VatLy  HoaHoc  SinhHoc
Nhom
1     4.84   4.96    4.82     4.84
2     5.78   5.65    8.99     8.72
3     9.33   9.04    9.00     9.16
4     8.70   8.72    5.85     5.83

Danh sách sinh viên trong từng nhóm:
  Nhóm 1 (6 SV): SV04, SV09, SV16, SV18, SV19, SV23
  Nhóm 2 (6 SV): SV02, SV07, SV12, SV13, SV17, SV22
  Nhóm 3 (6 SV): SV03, SV08, SV10, SV11, SV14, SV15
  Nhóm 4 (6 SV): SV01, SV05, SV06, SV20, SV21, SV24
```

Nhận xét: Bốn nhóm phản ánh đúng 4 kiểu học lực khác nhau: nhóm 1 cần bổ sung kiến thức ở cả 4 môn (trung bình dưới 5.0), nhóm 2 nổi trội khối Hóa - Sinh, nhóm 3 giỏi đều (trên 9.0) và nhóm 4 nổi trội khối Toán - Lý.

## Bài 3. Phân cụm phân cấp các thành phố dựa trên chỉ số kinh tế - xã hội

Yêu cầu: Phân cụm các thành phố dựa trên GDP bình quân đầu người, mức sống, tỷ lệ thất nghiệp và mức độ phát triển giáo dục, vẽ dendrogram và hiển thị các thành phố cùng cụm.

Code làm: [Bài 3](./Bai3.py)

Kết quả (18 thành phố, cắt dendrogram chọn 3 cụm):

```text
Chỉ số trung bình theo từng cụm thành phố:
     GDP_USD  MucSong  ThatNghiep  GiaoDuc
Cum
1    67200.0    88.00        2.68    93.00
2    17400.0    67.29        3.00    76.00
3     7950.0    52.00        5.60    64.17

Các thành phố thuộc cùng một cụm:
  Cụm 1 (5 thành phố): Zurich, Singapore, Sydney, Tokyo, Seoul
  Cụm 2 (7 thành phố): Kuala Lumpur, Bangkok, TP.HCM, Ha Noi, Da Nang, Hai Phong, Binh Duong
  Cụm 3 (6 thành phố): Can Tho, Hue, Vinh, Jakarta, Manila, Phnom Penh
```

Nhận xét: Sau khi chuẩn hóa 4 chỉ số về cùng thang đo, dendrogram tách gọn thành 3 tầng phát triển: nhóm đô thị thu nhập rất cao và giáo dục trên 90 (cụm 1), nhóm trung tâm kinh tế khu vực có thất nghiệp thấp khoảng 3% (cụm 2) và nhóm thành phố đang phát triển có GDP bình quân dưới 12,000 USD (cụm 3).

## Bài 4. Phân cụm khách hàng theo độ tuổi và chi tiêu với K-Means

Yêu cầu: Chạy K-Means trên dữ liệu khách hàng gồm độ tuổi và số tiền chi tiêu, vẽ biểu đồ phân tán, thử nhiều giá trị `K` và dùng phương pháp Elbow để chọn số cụm tối ưu.

Code làm: [Bài 4](./Bai4.py)

Kết quả (150 khách hàng, chuẩn hóa bằng `StandardScaler`):

```text
Bảng SSE (Elbow) và Silhouette Score theo số cụm K:
  K =  1 | SSE =  300.00 | Silhouette = N/A
  K =  2 | SSE =  158.82 | Silhouette = 0.4744
  K =  3 | SSE =   71.10 | Silhouette = 0.5921
  K =  4 | SSE =   23.13 | Silhouette = 0.7134
  K =  5 | SSE =   18.97 | Silhouette = 0.6414
  K =  6 | SSE =   15.54 | Silhouette = 0.5772

Thống kê trung bình theo từng cụm với K = 4:
     SoLuong  Tuoi_TB  ChiTieu_TB
Cum
0         35    26.11       14.54
1         35    53.03        6.01
2         40    24.08        4.51
3         40    46.08       17.57
```

Nhận xét: Cả biểu đồ Elbow (SSE giảm mạnh về 23.13 rồi đi ngang) lẫn chỉ số Silhouette cao nhất (0.7134) đều chốt số cụm tối ưu là `K = 4`. Khách hàng chia thành 4 nhóm rõ ràng theo tuổi và mức chi: trẻ chi thấp (4.51 triệu), trẻ chi cao (14.54 triệu), trung niên chi cao nhất (17.57 triệu) và lớn tuổi chi tiết kiệm (6.01 triệu).

## Bài 5. Phân cụm sản phẩm dựa trên phản hồi khách hàng với K-Means

Yêu cầu: Phân cụm sản phẩm dựa trên đánh giá chất lượng, mức giá, mẫu mã và độ bền (thang 1 đến 5, trong đó `MucGia` càng cao nghĩa là giá bán càng đắt), nhận xét từng cụm và đề xuất cải tiến.

Code làm: [Bài 5](./Bai5.py)

Kết quả (40 sản phẩm, Elbow và Silhouette chọn `K = 4` với Silhouette = 0.7886):

```text
Điểm đánh giá trung bình theo từng cụm sản phẩm:
     ChatLuong  MucGia  MauMa  DoBen  SoSP
Cum
0         3.04    1.70   2.36   3.45    10
1         4.62    3.00   4.47   4.58    10
2         2.09    4.51   3.40   1.89    10
3         3.38    2.37   4.66   2.21    10
```

Nhận xét và đề xuất cải tiến:
- Cụm 0 (10 sản phẩm): Giá rẻ (1.70), chất lượng và độ bền ở mức ổn nhưng mẫu mã kém nổi bật (2.36). Cần cải thiện kiểu dáng và bao bì nhưng giữ khung giá bình dân.
- Cụm 1 (10 sản phẩm): Nhóm tốt nhất với chất lượng 4.62, độ bền 4.58, mẫu mã 4.47 và giá ở mức vừa (3.00). Nên giữ ổn định dây chuyền sản xuất và đẩy làm sản phẩm chủ lực.
- Cụm 2 (10 sản phẩm): Giá bán cao (4.51) nhưng chất lượng (2.09) và độ bền (1.89) bị chê nhiều. Đây là nhóm cần ưu tiên kiểm tra lại vật liệu, quy trình QC và hạ giá cho hợp lý.
- Cụm 3 (10 sản phẩm): Mẫu mã đẹp (4.66), giá dễ tiếp cận (2.37) nhưng độ bền thấp (2.21). Cần nâng chất liệu gia công để hạn chế lỗi hỏng sớm sau khi mua.
