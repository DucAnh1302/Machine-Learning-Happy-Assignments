# Bài tập ở nhà Lab 5 (Giảm chiều dữ liệu với PCA và LDA)

## Bài 1. Kết hợp PCA và K-Means để phân cụm dữ liệu Digits

Mô tả: Giảm chiều bộ dữ liệu chữ số viết tay Digits (1.797 ảnh kích thước `8x8` tương ứng 64 đặc trưng, 10 lớp từ `0` đến `9`) xuống 2 chiều bằng PCA trước khi phân cụm K-Means.

Yêu cầu:
1. Tải tập dữ liệu Digits từ `sklearn.datasets`.
2. Dùng PCA giảm dữ liệu xuống 2 chiều và trực quan hóa các cụm.
3. Dùng K-Means phân cụm dữ liệu sau khi giảm chiều.
4. So sánh kết quả phân cụm với nhãn thực tế và hiển thị độ chính xác.

Bài làm:
- Ta chuẩn hóa dữ liệu bằng `StandardScaler`, giảm xuống 2 chiều với `PCA(n_components=2)` rồi chạy `KMeans(n_clusters=10, random_state=42, n_init=10)`.
- Vì chỉ số cụm do K-Means sinh ra không theo thứ tự chữ số `0..9`, ta dùng thuật toán Hungarian (`scipy.optimize.linear_sum_assignment`) để ghép cặp tối ưu từng cụm với nhãn chữ số thật trước khi tính `Accuracy` và ma trận nhầm lẫn, đồng thời đối chiếu với K-Means chạy trực tiếp trên không gian 64 chiều.
- Code làm: [Bài 1](./Bai1.py)

Kết quả:

```text
Bộ dữ liệu Digits: 1797 mẫu, 64 đặc trưng, 10 lớp (0-9)
Phương sai giữ lại sau PCA 2D: PC1 = 12.03%, PC2 = 9.56% (Tổng = 21.59%)

Bảng đánh giá kết quả phân cụm K-Means (K = 10) so với nhãn thực tế:
                 KhongGian  Accuracy_SauAnhXa (%)    ARI  Silhouette_2D
Sau PCA 2D (64 -> 2 chiều)                  51.86 0.3259         0.3778
Dữ liệu chuẩn hóa 64 chiều                  66.28 0.5344            NaN
```

Nhận xét:
- Khi nén mạnh từ 64 pixel xuống chỉ còn 2 trục chính, PCA giữ lại được 21.59% phương sai nên một số chữ số có nét cong tương tự nhau (như `1`, `8`, `9` hoặc `3`, `5`) bị chồng lấn trên mặt phẳng 2D.
- Dù vậy, K-Means trên không gian 2D vẫn gom đúng 51.86% số ảnh (`ARI = 0.3259`), đặc biệt tách khá gọn các chữ số có hình dáng riêng biệt như `0` (126/178 ảnh), `4` (147/181 ảnh) và `6` (160/181 ảnh). Nếu mục tiêu chính là độ chính xác phân cụm thay vì vẽ mặt phẳng 2D, giữ nhiều thành phần chính hơn hoặc chạy trên không gian 64 chiều (`66.28%`) sẽ hạn chế mất thông tin hơn.

## Bài 2. Dùng LDA giảm chiều để phân loại đa lớp với Logistic Regression

Mô tả: Áp dụng LDA giảm số chiều tập Digits từ 64 xuống 9 thành phần rồi huấn luyện `LogisticRegression` phân loại 10 chữ số.

Yêu cầu:
1. Tải tập dữ liệu Digits từ `sklearn.datasets`.
2. Áp dụng LDA giảm chiều dữ liệu xuống còn 9 thành phần.
3. Huấn luyện `LogisticRegression` trên dữ liệu đã giảm chiều và kiểm tra độ chính xác.
4. So sánh độ chính xác giữa dữ liệu gốc trước giảm chiều và dữ liệu sau giảm chiều bằng LDA.

Bài làm:
- Vì LDA là phương pháp có giám sát sử dụng nhãn lớp `y`, ta chia `train_test_split` (70% train, 30% test có `stratify=y`) trước, sau đó chỉ fit `StandardScaler` và `LDA(n_components=9)` trên tập train rồi mới biến đổi tập test để tránh rò rỉ nhãn kiểm tra.
- Code làm: [Bài 2](./Bai2.py)

Kết quả:

```text
Bộ dữ liệu Digits: 1797 mẫu, 64 đặc trưng, 10 lớp (0-9)

Tỷ lệ phương sai phân biệt của 9 thành phần LDA (trên tập train):
  LD1: 28.82% | LD2: 18.70% | LD3: 16.76% | LD4: 11.62% | LD5: 8.04%
  LD6:  6.64% | LD7:  4.21% | LD8:  3.09% | LD9:  2.12%
Tổng phương sai phân biệt giữ lại: 100.00%

Kết quả so sánh trên tập kiểm tra (540 mẫu):
                               MoHinh  SoChieu  Accuracy (%)  Macro_F1  SoMauSai
    Logistic Regression (Dữ liệu gốc)       64         98.15    0.9814        10
Logistic Regression (Sau LDA 9 chiều)        9         95.37    0.9534        25
```

Ma trận nhầm lẫn của mô hình sau LDA 9 chiều (95.37%):

```text
[[52  0  0  0  1  0  1  0  0  0]
 [ 0 50  1  0  1  0  1  0  2  0]
 [ 0  0 51  2  0  0  0  0  0  0]
 [ 0  0  0 55  0  0  0  0  0  0]
 [ 0  0  0  0 52  0  1  0  1  0]
 [ 0  0  0  0  0 53  0  0  0  2]
 [ 0  0  0  0  0  0 54  0  0  0]
 [ 0  0  0  0  2  0  0 52  0  0]
 [ 0  4  0  0  0  0  0  1 46  1]
 [ 0  0  0  0  1  0  0  1  2 50]]
```

Nhận xét:
- Với 10 lớp chữ số, LDA nén dữ liệu từ 64 đặc trưng xuống tối đa `10 - 1 = 9` chiều (giảm gần 86% số lượng biến đầu vào) nhưng vẫn đạt độ chính xác 95.37% trên 540 ảnh kiểm tra (`Macro F1 = 0.9534`), trong đó các chữ số `3` và `6` đạt Recall 100%.
- Mô hình trên 64 chiều gốc nhỉnh hơn khoảng 2.78% (`98.15%` so với `95.37%`) vì giả định ma trận hiệp phương sai chung và phân phối chuẩn của LDA không khớp hoàn toàn với dữ liệu ảnh pixel rời rạc; bù lại bản LDA 9 chiều gọn nhẹ hơn rất nhiều khi huấn luyện và suy luận.
