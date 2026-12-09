# Bài tập ở nhà

## Bài 1

Bài 1. Phân loại dữ liệu người dùng ngân hàng

Mục tiêu: Xây dựng mô hình phân loại xem một khách hàng có khả năng mở tài khoản tiết kiệm hay không.

Dữ liệu: Bộ dữ liệu Bank Marketing (từ Kaggle hoặc UCI).
- Mỗi hàng đại diện cho một khách hàng của ngân hàng với các đặc trưng như tuổi, nghề nghiệp, tình trạng hôn nhân, thông tin chiến dịch gọi điện.
- Nhãn đầu ra (`yes` hoặc `no`) cho biết khách hàng có đăng ký gửi tiết kiệm dài hạn hay không.

Yêu cầu: Lần lượt dùng thuật toán Naïve Bayes và Decision Tree để xây dựng mô hình phân loại và so sánh độ chính xác đạt được.

Bài làm:
1. Đường link lấy dataset: [Bank Marketing (Kaggle)](https://www.kaggle.com/code/peimandaii/bank-marketing?select=bank-additional-full.csv)
2. Dataset đã tải về nằm tại: `dataset/bank-additional-full.csv`
3. Code làm: [Code bài tập ở nhà 1](./Bai1.py)

Kết quả (chia 80% train và 20% test, 8.238 mẫu kiểm tra):
- Gaussian Naïve Bayes: độ chính xác 85.06% (ma trận nhầm lẫn: `[[6432, 871], [360, 575]]`)
- Decision Tree: độ chính xác 88.87% (ma trận nhầm lẫn: `[[6838, 465], [452, 483]]`)

Nhận xét: Decision Tree đạt độ chính xác cao hơn Gaussian Naïve Bayes khoảng 3.8% trên tập dữ liệu bảng có nhiều đặc trưng phân loại. Do tập dữ liệu mất cân bằng mạnh (lớp `no` chiếm gần 89%), điểm F1 của lớp `yes` ở cả hai mô hình vẫn ở mức trung bình (0.48 với Gaussian NB và 0.51 với Decision Tree).

## Bài 2

Bài 2. Phân loại dữ liệu chữ số với Naive Bayes và Decision Tree

Mô tả: Sử dụng lần lượt Naive Bayes và Decision Tree để phân loại chữ số viết tay trong tập dữ liệu Digits.

Yêu cầu:
1. Tải tập dữ liệu Digits từ `sklearn.datasets`.
2. Chuẩn hóa dữ liệu và phân chia thành tập huấn luyện và tập kiểm tra.
3. Huấn luyện mô hình Gaussian Naive Bayes và Decision Tree để phân loại 10 lớp chữ số viết tay (`0` đến `9`).
4. Hiển thị ma trận nhầm lẫn (Confusion Matrix) để đánh giá mô hình.

Bài làm:
1. Dataset lấy từ `sklearn.datasets` (`load_digits`, 1.797 ảnh 8x8 tương ứng 64 đặc trưng, 10 lớp từ 0 đến 9)
2. Code làm: [Code bài tập ở nhà 2](./Bai2.py)

Kết quả (chia 80% train và 20% test có `stratify=y`, chuẩn hóa `MinMaxScaler`, 360 mẫu kiểm tra):
- Gaussian Naïve Bayes: độ chính xác 78.61% (macro F1 = 0.79)
- Decision Tree (`random_state=42`): độ chính xác 82.50% (macro F1 = 0.82)

Ma trận nhầm lẫn của Decision Tree (82.50%):

```text
[[35  0  0  0  0  0  0  0  1  0]
 [ 0 26  2  1  1  0  1  1  4  0]
 [ 1  0 28  3  0  1  2  0  0  0]
 [ 0  0  2 30  0  1  1  1  0  2]
 [ 1  0  1  1 31  0  1  0  1  0]
 [ 0  0  0  0  1 35  0  0  0  1]
 [ 1  1  0  0  1  2 30  0  1  0]
 [ 0  1  1  0  2  0  0 31  0  1]
 [ 0  3  1  0  0  1  2  2 24  2]
 [ 0  0  1  3  0  0  0  2  3 27]]
```

Nhận xét: Decision Tree cho kết quả nhỉnh hơn Gaussian Naïve Bayes gần 4% (82.50% so với 78.61%). Gaussian Naïve Bayes giả định các pixel độc lập và tuân theo phân phối chuẩn nên dễ nhầm ở một số chữ số có nét gần giống nhau (ví dụ 16 trên 35 mẫu chữ số 2 bị đoán nhầm sang chữ số 8).
