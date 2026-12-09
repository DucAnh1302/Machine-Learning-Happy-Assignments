# Bài tập về nhà Lab 2 (KNN và SVM)

## Bài 1. Thực nghiệm các giá trị kernel khác nhau của SVM

Yêu cầu: Thực nghiệm với các hàm kernel khác nhau để đánh giá hiệu suất của mô hình SVM.

Ở bài này mình dùng lại bộ dữ liệu Breast Cancer (569 mẫu, 30 đặc trưng) từ bài mẫu SVM `BaiTapMau2.py`, chia 80% train và 20% test có giữ tỷ lệ lớp (`stratify=y`), chuẩn hóa bằng `StandardScaler` rồi chạy lần lượt 4 kernel: `linear`, `poly` (bậc 3), `rbf` và `sigmoid` với `C=1.0`, `gamma='scale'`.

Code làm: [Bài 1](./Bai1.py)

Kết quả:

```text
Bộ dữ liệu Breast Cancer: 569 mẫu, 30 đặc trưng

BẢNG SO SÁNH HIỆU SUẤT CÁC KERNEL CỦA SVM (BREAST CANCER)
 Kernel  Accuracy (%)  Weighted F1  Số mẫu đoán sai
    rbf         98.25       0.9825                2
 linear         97.37       0.9737                3
sigmoid         92.98       0.9301                8
   poly         91.23       0.9092               10

Kernel đạt kết quả tốt nhất: 'rbf' với Accuracy = 98.25% (sai 2/114 mẫu).
```

Ma trận nhầm lẫn của 2 kernel cao nhất:

```text
Kernel rbf (98.25%):
[[41  1]
 [ 1 71]]

Kernel linear (97.37%):
[[41  1]
 [ 2 70]]
```

Nhận xét:
- `rbf` đạt độ chính xác cao nhất (98.25%), chỉ nhầm 1 ca ác tính và 1 ca lành tính trên 114 mẫu kiểm tra.
- `linear` bám rất sát ở mức 97.37% (sai 3 mẫu), cho thấy dữ liệu Breast Cancer sau khi chuẩn hóa đã khá dễ tách bằng siêu phẳng tuyến tính.
- `poly` bậc 3 có độ chính xác thấp nhất (91.23%) vì bỏ sót tới 10 trên 42 ca ác tính (recall của lớp Malignant chỉ còn 0.76), không phù hợp với bài toán y tế.

## Bài 2. Dùng GridSearchCV tìm siêu tham số tối ưu cho SVM

Yêu cầu: Tìm hiểu và áp dụng `GridSearchCV` để tìm bộ siêu tham số tốt nhất cho mô hình SVM.

Mình tiếp tục dùng bộ Breast Cancer và ghép `StandardScaler` với `SVC` vào một `Pipeline` trước khi đưa vào `GridSearchCV(cv=5)` để từng fold cross-validation tự chuẩn hóa riêng, tránh rò rỉ dữ liệu. Lưới tìm kiếm quét qua `linear`, `rbf`, `poly` với nhiều giá trị `C`, `gamma` và `degree`.

Code làm: [Bài 2](./Bai2.py)

Kết quả:

```text
MÔ HÌNH SVM MẶC ĐỊNH (kernel='rbf', C=1.0, gamma='scale')
Độ chính xác trên tập Test: 0.9825 (98.25%)
Weighted F1-score:          0.9825

KẾT QUẢ GRIDSEARCHCV
Bộ siêu tham số tối ưu: {'svm__C': 10, 'svm__gamma': 0.01, 'svm__kernel': 'rbf'}
Độ chính xác trung bình CV (5-fold): 0.9802 (98.02%)

Top 5 cấu hình có điểm CV cao nhất:
  Hạng 1: CV Accuracy = 98.02% (+/- 1.62%) | {'svm__C': 10, 'svm__gamma': 0.01, 'svm__kernel': 'rbf'}
  Hạng 2: CV Accuracy = 97.80% (+/- 1.39%) | {'svm__C': 0.1, 'svm__kernel': 'linear'}
  Hạng 2: CV Accuracy = 97.80% (+/- 1.55%) | {'svm__C': 100, 'svm__gamma': 0.001, 'svm__kernel': 'rbf'}
  Hạng 4: CV Accuracy = 97.36% (+/- 1.49%) | {'svm__C': 0.01, 'svm__kernel': 'linear'}
  Hạng 4: CV Accuracy = 97.36% (+/- 1.49%) | {'svm__C': 10, 'svm__gamma': 0.001, 'svm__kernel': 'rbf'}

SO SÁNH TRÊN TẬP TEST: MẶC ĐỊNH VS TỐI ƯU GRIDSEARCHCV
SVM mặc định:  Accuracy = 98.25% | Weighted F1 = 0.9825
SVM tối ưu:    Accuracy = 98.25% | Weighted F1 = 0.9825

Ma trận nhầm lẫn của mô hình tối ưu:
[[41  1]
 [ 1 71]]
```

Nhận xét:
- Bộ tham số đạt điểm cross-validation 5-fold cao nhất là `kernel='rbf'`, `C=10`, `gamma=0.01` với trung bình 98.02%. Xếp ngay sau là `linear` với `C=0.1` (97.80%), độ lệch chuẩn giữa các fold cũng thấp (1.39%).
- Trên tập test 114 mẫu, mô hình tối ưu bằng `GridSearchCV` đạt cùng mức 98.25% với bản mặc định vì cấu hình mặc định `rbf` của scikit-learn vốn đã khớp rất tốt với bộ Breast Cancer. Dù vậy, chạy `GridSearchCV` vẫn cần thiết để kiểm tra độ ổn định của tham số qua 5 fold.

## Bài 3. Phân loại chữ số viết tay (Digits) bằng KNN và SVM

Yêu cầu:
1. Tải tập dữ liệu Digits từ `sklearn.datasets`.
2. Chuẩn hóa dữ liệu và phân chia thành tập huấn luyện và tập kiểm tra.
3. Huấn luyện lần lượt mô hình KNN, SVM (với kernel `poly` và `rbf`).
4. So sánh độ chính xác của các mô hình và hiển thị ma trận nhầm lẫn.

Code làm: [Bài 3](./Bai3.py)

Mình viết chương trình có menu chọn từng mô hình hoặc chọn mục 4 để chạy so sánh tổng hợp cả 3 mô hình trên 360 mẫu test (tỷ lệ chia 80/20 có `stratify=y`, chuẩn hóa bằng `StandardScaler`).

Kết quả chọn mục 4 (so sánh tổng hợp):

```text
Bộ dữ liệu Digits: 1797 mẫu, 64 đặc trưng (ảnh 8x8), 10 lớp (0-9)

MÔ HÌNH KNN TRÊN TẬP DỮ LIỆU DIGITS
  K = 1 -> Accuracy: 0.9667 (96.67%)
  K = 3 -> Accuracy: 0.9667 (96.67%)
  K = 5 -> Accuracy: 0.9639 (96.39%)
  K = 7 -> Accuracy: 0.9667 (96.67%)
  K = 9 -> Accuracy: 0.9639 (96.39%)
Chọn K tốt nhất: K = 1 với độ chính xác: 96.67%

BẢNG SO SÁNH KNN VÀ SVM TRÊN TẬP DỮ LIỆU DIGITS
            Mô hình  Accuracy (%)  Macro F1  Số mẫu sai
          KNN (K=1)         96.67    0.9662          12
SVM (kernel='poly')         97.22    0.9727          10
 SVM (kernel='rbf')         97.50    0.9748           9
```

Ma trận nhầm lẫn của mô hình cao nhất (`SVM kernel='rbf'`, 97.50%):

```text
[[36  0  0  0  0  0  0  0  0  0]
 [ 0 35  0  0  1  0  0  0  0  0]
 [ 0  0 35  0  0  0  0  0  0  0]
 [ 0  0  0 37  0  0  0  0  0  0]
 [ 0  0  0  0 35  0  0  1  0  0]
 [ 0  0  0  0  0 37  0  0  0  0]
 [ 0  0  0  0  0  0 36  0  0  0]
 [ 0  0  0  0  0  1  0 35  0  0]
 [ 0  2  0  0  1  0  0  0 32  0]
 [ 0  0  0  0  0  0  1  2  0 33]]
```

Nhận xét:
- Cả KNN và SVM đều cho độ chính xác cao trên bộ Digits (trên 96.6%), trong đó SVM `rbf` đứng đầu với 97.50% (chỉ sai 9 trên 360 ảnh), tiếp theo là SVM `poly` (97.22%, sai 10 ảnh) và KNN (96.67%, sai 12 ảnh).
- Quan sát ma trận nhầm lẫn của cả 3 mô hình thì các số như 0, 3, 5 gần như được nhận diện đúng tuyệt đối, còn nhầm lẫn tập trung chủ yếu ở số 8 và số 9 (ví dụ KNN nhầm 3 ảnh số 8 thành số 1, SVM `rbf` nhầm 2 ảnh số 8 thành số 1 và 2 ảnh số 9 thành số 7).
