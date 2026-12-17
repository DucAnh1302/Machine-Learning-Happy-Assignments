# Bài tập mẫu Lab 5 (Giảm chiều dữ liệu với PCA và LDA)

## 1. PCA (Principal Component Analysis)

PCA là phương pháp giảm chiều không giám sát, tìm các trục trực giao mới (thành phần chính) có phương sai lớn nhất trên dữ liệu đã chuẩn hóa. Nhờ giữ lại phần lớn thông tin biến thiên trên số chiều ít hơn, PCA giúp trực quan hóa dữ liệu nhiều chiều và giảm chi phí tính toán cho mô hình phía sau.

### Bài tập mẫu 1: Giảm chiều dữ liệu Iris bằng PCA

Chuẩn hóa tập dữ liệu Iris (150 mẫu, 4 đặc trưng) bằng `StandardScaler`, sau đó chiếu xuống 2 thành phần chính đầu tiên để quan sát trên mặt phẳng 2D.

Code làm: [Bài tập mẫu 1](./BaiTapMau1.py)

Kết quả:

```text
Bộ dữ liệu Iris: 150 mẫu, giảm từ 4 chiều xuống 2 chiều
Tỷ lệ phương sai giữ lại bởi từng thành phần: PC1 = 72.96%, PC2 = 22.85%
Tổng tỷ lệ phương sai giữ lại: 95.81%
```

Nhận xét: Chỉ với 2 trục đầu tiên, PCA đã giữ lại 95.81% phương sai của 4 đặc trưng gốc (riêng `PC1` chiếm 72.96%). Trên mặt phẳng `PC1 - PC2`, lớp `setosa` tách rời hẳn sang một phía, còn `versicolor` và `virginica` nằm sát nhau dọc theo trục `PC1`.

### Bài tập mẫu 2: Kết hợp PCA 2D với phân lớp SVM

Chia dữ liệu Iris theo tỷ lệ 70% train và 30% test, chuẩn hóa và fit `PCA(n_components=2)` trên tập train để tránh rò rỉ dữ liệu, rồi huấn luyện `SVC(kernel='linear', C=1.0)`.

Code làm: [Bài tập mẫu 2](./BaiTapMau2.py)

Kết quả:

```text
Tỷ lệ phương sai giữ lại (trên tập train): PC1 = 70.70%, PC2 = 24.51%
Tổng tỷ lệ phương sai giữ lại: 95.21%

Độ chính xác của SVM sau khi giảm chiều bằng PCA: 93.33%
Ma trận nhầm lẫn:
[[19  0  0]
 [ 0 11  2]
 [ 0  1 12]]
```

Nhận xét: Dù giảm một nửa số chiều (từ 4 xuống 2), mô hình SVM tuyến tính vẫn đạt độ chính xác 93.33% trên 45 mẫu kiểm tra, chỉ nhầm 3 mẫu ở vùng giáp ranh giữa `versicolor` và `virginica`.

## 2. LDA (Linear Discriminant Analysis)

Khác với PCA chỉ dựa vào phương sai tổng thể, LDA là kỹ thuật giảm chiều có giám sát, tận dụng nhãn lớp để tối đa hóa khoảng cách giữa tâm các lớp và thu hẹp độ phân tán bên trong từng lớp. Với tập dữ liệu có `d` đặc trưng và `C` lớp, số chiều tối đa của LDA là `min(d, C - 1)`.

### Bài tập mẫu 3: Giảm chiều bằng LDA kết hợp Logistic Regression

Trên cùng phép chia 70/30 của bộ Iris, ta chuẩn hóa dữ liệu, fit `LDA(n_components=2)` kèm nhãn `y_train` rồi đưa vào `LogisticRegression`.

Code làm: [Bài tập mẫu 3](./BaiTapMau3.py)

Kết quả:

```text
Tỷ lệ phương sai phân biệt mỗi thành phần: LD1 = 98.88%, LD2 = 1.12%
Tổng tỷ lệ phương sai phân biệt giữ lại: 100.00%

Độ chính xác của Logistic Regression sau khi giảm chiều bằng LDA: 100.00%
Ma trận nhầm lẫn:
[[19  0  0]
 [ 0 13  0]
 [ 0  0 13]]
```

Nhận xét: Vì có sử dụng thông tin nhãn khi tìm trục chiếu, riêng trục `LD1` đã gom 98.88% khả năng phân biệt giữa 3 loài hoa, giúp `LogisticRegression` phân loại đúng toàn bộ 45/45 mẫu kiểm tra (cao hơn mức 93.33% khi dùng PCA không giám sát ở Bài tập mẫu 2).

# Bài tập tại lớp

## Bài 1. Dùng PCA xác định số lượng thành phần chính cần thiết trên tập Wine

Yêu cầu: Tải bộ dữ liệu Wine từ `sklearn.datasets`, chuẩn hóa dữ liệu, tính tỷ lệ phương sai của từng thành phần chính, vẽ biểu đồ Scree Plot kèm đường phương sai tích lũy để tìm số thành phần giữ lại ít nhất 95% phương sai.

Bài làm:
- Bộ Wine gồm 178 mẫu rượu với 13 đặc trưng hóa học có đơn vị rất lệch nhau (ví dụ `proline` lên tới hàng nghìn còn `nonflavanoid_phenols` dưới 1), nên ta chuẩn hóa bằng `StandardScaler` trước khi chạy `PCA()`.
- Code làm: [Bài 1](./Bai1.py)

Kết quả:

```text
Bộ dữ liệu Wine: 178 mẫu, 13 đặc trưng, 3 lớp

Bảng phương sai của từng thành phần chính trên tập Wine:
ThanhPhan  Eigenvalue  PhuongSai_Rieng (%)  PhuongSai_TichLuy (%)
      PC1      4.7324                36.20                  36.20
      PC2      2.5111                19.21                  55.41
      PC3      1.4542                11.12                  66.53
      PC4      0.9242                 7.07                  73.60
      PC5      0.8580                 6.56                  80.16
      PC6      0.6453                 4.94                  85.10
      PC7      0.5541                 4.24                  89.34
      PC8      0.3505                 2.68                  92.02
      PC9      0.2905                 2.22                  94.24
     PC10      0.2523                 1.93                  96.17
     PC11      0.2271                 1.74                  97.91
     PC12      0.1697                 1.30                  99.20
     PC13      0.1040                 0.80                 100.00

Số lượng thành phần chính cần thiết để giữ lại ít nhất 95% phương sai: k = 10 (tích lũy đạt 96.17%)
Kích thước dữ liệu sau khi giảm chiều: (178, 13) -> (178, 10)
```

Nhận xét: Ba thành phần đầu gom được 66.53% phương sai, đến `PC9` đạt 94.24% (vẫn thiếu một chút so với mốc 95%) và tại `k = 10` phương sai tích lũy vượt ngưỡng với 96.17%. Như vậy trên bộ Wine ta cần giữ 10 thành phần chính nếu đặt yêu cầu bảo toàn từ 95% phương sai tổng thể trở lên.

## Bài 2. Giảm chiều dữ liệu Iris xuống 2D và 3D với PCA

Yêu cầu: Giảm số chiều tập Iris từ 4 xuống 2 và 3 bằng PCA, trực quan hóa dữ liệu trên không gian 2D và 3D, đồng thời so sánh tỷ lệ phương sai giữ lại.

Code làm: [Bài 2](./Bai2.py)

Kết quả:

```text
Phương sai từng thành phần chính (Iris):
  PC1: 72.96%
  PC2: 22.85%
  PC3: 3.67%

Bảng so sánh tỷ lệ phương sai giữ lại giữa PCA 2D và PCA 3D:
               MoHinh  SoChieu  PhuongSai_GiuLai (%)  PhuongSai_MatDi (%)
PCA 2D (4 -> 2 chiều)        2                 95.81                 4.19
PCA 3D (4 -> 3 chiều)        3                 99.48                 0.52

Tăng từ 2D lên 3D giúp giữ thêm 3.67% phương sai (từ PC3).
```

Nhận xét: Ngay ở 2 chiều, PCA đã giữ được 95.81% lượng thông tin nên rất thuận tiện cho việc vẽ biểu đồ phẳng. Khi mở rộng lên 3 chiều, `PC3` đóng góp thêm 3.67% đưa tổng phương sai lên tới 99.48% (chỉ hao hụt 0.52% của `PC4`), giúp tách rõ thêm các điểm nằm chồng lấp giữa hai loài `versicolor` và `virginica` theo chiều sâu.

## Bài 3. Xác định số thành phần cần thiết với LDA trên tập Wine

Yêu cầu: Chuẩn hóa dữ liệu Wine, áp dụng LDA giảm từ 13 chiều xuống số chiều tối thiểu cần thiết để phân biệt tốt nhất các lớp và hiển thị tỷ lệ phương sai phân biệt giữ lại.

Bài làm:
- Vì bộ Wine có `C = 3` lớp rượu và `d = 13` đặc trưng nên hạng của ma trận tán xạ giữa các lớp tối đa là `min(13, 3 - 1) = 2`. Ta chạy LDA với `1` và `2` thành phần, đồng thời kiểm chứng lại bằng `LogisticRegression` trên tập test (chia 70/30 có `stratify=y`).
- Code làm: [Bài 3](./Bai3.py)

Kết quả:

```text
Bộ dữ liệu Wine: 178 mẫu, d = 13 đặc trưng, C = 3 lớp
Số thành phần phân biệt tối đa của LDA: min(d, C - 1) = min(13, 3 - 1) = 2

Tỷ lệ phương sai phân biệt giữa các lớp (Explained Discriminant Variance):
  LD1: 68.75% (tích lũy: 68.75%)
  LD2: 31.25% (tích lũy: 100.00%)

Đối chiếu hiệu quả phân lớp với Logistic Regression:
               CauHinh  PhuongSaiPhanBiet (%)  Test_Accuracy (%)
 LDA 1 chiều (13 -> 1)                  66.69              90.74
 LDA 2 chiều (13 -> 2)                 100.00              98.15
Dữ liệu gốc (13 chiều)                 100.00              98.15
```

Nhận xét: Trong khi PCA ở Bài 1 cần tới 10 chiều để giữ 95% phương sai chung, LDA chỉ cần đúng 2 thành phần (`LD1` chiếm 68.75% và `LD2` chiếm 31.25%) là bảo toàn trọn 100% phương sai phân biệt giữa 3 lớp rượu. Khi đưa vào `LogisticRegression`, không gian LDA 2 chiều đạt độ chính xác 98.15%, bằng đúng mô hình chạy trên đủ 13 đặc trưng gốc và cao hơn rõ so với khi chỉ giữ 1 chiều LDA (90.74%).
