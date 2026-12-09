# Thuật toán KNN (K-Nearest Neighbors)

KNN là một thuật toán máy học dùng cho cả phân loại và hồi quy. Thuật toán này dựa 
trên giả định rằng những điểm dữ liệu gần nhau trong không gian đặc trưng sẽ có xu hướng 
thuộc cùng một nhãn hoặc giá trị mục tiêu tương tự nhau. 

Nguyên lý hoạt động của KNN: 
- Xác định tham số K: Chọn số lượng hàng xóm gần nhất (K) để xem xét khi ra quyết định. 
- Tính khoảng cách: Đo khoảng cách từ điểm cần dự đoán tới tất cả các điểm khác trong tập dữ liệu (khoảng cách Euclidean thường được sử dụng). 
- Tìm K điểm gần nhất: Sắp xếp các điểm theo khoảng cách, sau đó chọn K điểm gần nhất. 

Phân loại hoặc hồi quy: 
- Đối với phân loại: Lấy nhãn mà phần lớn các điểm trong K điểm gần nhất. 
- Đối với hồi quy: Tính trung bình giá trị mục tiêu của K điểm gần nhất. 

Ưu điểm và Nhược điểm của KNN: 

Ưu điểm: 
- Đơn giản và dễ hiểu. 
- Hiệu quả với dữ liệu có mối quan hệ phi tuyến. 

Nhược điểm: 
- Nhạy cảm với dữ liệu nhiễu và các đặc trưng không quan trọng. 
- Yêu cầu bộ nhớ lớn khi xử lý với dữ liệu có số lượng mẫu lớn. 
- Phụ thuộc vào việc chọn K thích hợp và phương pháp tính khoảng cách. 

Ví dụ minh họa: Phân loại loài hoa Iris bằng KNN, tập dữ liệu Iris (có thể lấy từ thư viện sklearn hoặc Kaggle). 

Dữ liệu: Tập dữ liệu Iris gồm có 150 mẫu với 4 đặc trưng 
    1. Chiều dài đài hoa (sepal length) 
    2. Chiều rộng đài hoa (sepal width) 
    3. Chiều dài cánh hoa (petal length)
    4. Chiều rộng cánh hoa (petal width) 
    5. Mỗi mẫu thuộc về một trong ba loài (3 loại): Setosa, Versicolor, hoặc Virginica.

Code làm: [Bài tập mẫu 1](/Lab2/BaiTapTaiLop/BaiTapMau1.py)

Kết quả:
> Độ chính xác của mô hình KNN với K=3: 1.00
> Ma trận nhầm lẫn:
> 
>     10  0  0
>      0  9  0
>      0  0 11
> 
> Báo cáo phân loại:
>                     precision    recall  f1-score   support
> 
>             0           1.00      1.00      1.00        10
>             1           1.00      1.00      1.00         9
>             2           1.00      1.00      1.00        11
> 
>     accuracy                                1.00        30
>     macro avg           1.00      1.00      1.00        30
>     weighted avg        1.00      1.00      1.00        30
> 
# SVM (Support Vector Machine)

SVM là một thuật toán máy học mạnh mẽ, chủ yếu dùng cho bài toán phân loại và hồi quy. SVM là một mô hình giám sát hoạt động bằng cách tìm một siêu phẳng phân tách dữ liệu theo nhãn mục tiêu, với mục tiêu tạo ra khoảng cách tối đa giữa các lớp dữ liệu khác nhau. 

Ý tưởng chính của SVM 
 
- Siêu phẳng phân tách: SVM cố gắng tìm một siêu phẳng tốt nhất (hyperplane) để phân 
tách các điểm dữ liệu thuộc các lớp khác nhau trong không gian đặc trưng. 
- Tối đa hóa khoảng cách: Khoảng cách giữa siêu phẳng và các điểm dữ liệu gần nhất của từng lớp (gọi là các support vectors) được tối đa hóa. 
- Nhân (Kernel): SVM có thể sử dụng các hàm Kernel (hạt nhân) như RBF (Radial Basis 
Function), Linear, Polynomial,... để phân loại dữ liệu phi tuyến, tức là chuyển đổi dữ liệu vào một không gian mới giúp phân tách dễ dàng hơn. 

Ví dụ minh họa sử dụng SVM trên bộ dữ liệu Breast Cancer từ thư viện sklearn:

- Bộ dữ liệu này bao gồm các thông tin về tế bào ung thư vú, và yêu cầu là phân loại các 
mẫu thành lành tính hoặc ác tính.

Code làm: [Bài tập mẫu 2](/Lab2/BaiTapTaiLop/BaiTapMau2.py)

Kết quả:

> Độ chính xác của mô hình SVM: 0.98
> Ma trận nhầm lẫn:
> [[41  2]
>  [ 0 71]]
> Báo cáo phân loại:
>               precision    recall  f1-score   support
> 
>            0       1.00      0.95      0.98        43
>            1       0.97      1.00      0.99        71
> 
>     accuracy                           0.98       114
>    macro avg       0.99      0.98      0.98       114
> weighted avg       0.98      0.98      0.98       114

# Bài tập tại lớp
## Bài 1.Thực nghiệm lại code mẫu KNN với các yêu cầu: 

1. Thực nghiệm với các giá trị K khác nhau để tìm ra giá trị K tối ưu. 
2. Chuẩn hóa dữ liệu đầu vào để tránh ảnh hưởng của các đặc trưng có đơn vị hoặc phạm vi khác nhau. 
3. Thực nghiệm với các đơn vị tính khoảng cách khác nhau như khoảng cách Manhattan, 
Minkowski để xem sự thay đổi trong hiệu quả của mô hình.

Code làm: [Bài 1](/Lab2/BaiTapTaiLop/Bai1.py)

Kết quả:

> Chọn bài tập để thực hiện:
> 1. Thực nghiệm với các giá trị K khác nhau để tìm ra giá trị K tối ưu. 
> 2. Chuẩn hóa dữ liệu đầu vào để tránh ảnh hưởng của các đặc trưng có đơn vị hoặc phạm vi khác nhau.
> 3. Thực nghiệm với các đơn vị tính khoảng cách khác nhau như khoảng cách Manhattan, Minkowski để xem sự thay đổi trong hiệu quả > của mô hình. 
> 0. Thoát chương trình.
> Nhập lựa chọn (1/2/3/0): 1
> Độ chính xác của mô hình KNN với K=1: 1.00
> Độ chính xác của mô hình KNN với K=2: 1.00
> Độ chính xác của mô hình KNN với K=3: 1.00
> Độ chính xác của mô hình KNN với K=4: 1.00
> Độ chính xác của mô hình KNN với K=5: 1.00
> Độ chính xác của mô hình KNN với K=6: 1.00
> Độ chính xác của mô hình KNN với K=7: 0.97
> Độ chính xác của mô hình KNN với K=8: 1.00
> Độ chính xác của mô hình KNN với K=9: 1.00
> Độ chính xác của mô hình KNN với K=10: 1.00
> K tốt nhất: 1 với độ chính xác: 1.00
> Độ chính xác của mô hình KNN với K=1: 1.00
> Ma trận nhầm lẫn:
> [[10  0  0]
>  [ 0  9  0]
>  [ 0  0 11]]
> Báo cáo phân loại:
>               precision    recall  f1-score   support
> 
>            0       1.00      1.00      1.00        10
>            1       1.00      1.00      1.00         9
>            2       1.00      1.00      1.00        11
> 
>     accuracy                           1.00        30
>    macro avg       1.00      1.00      1.00        30
> weighted avg       1.00      1.00      1.00        30
> 
> 
> Chọn bài tập để thực hiện:
> 1. Thực nghiệm với các giá trị K khác nhau để tìm ra giá trị K tối ưu. 
> 2. Chuẩn hóa dữ liệu đầu vào để tránh ảnh hưởng của các đặc trưng có đơn vị hoặc phạm vi khác nhau.
> 3. Thực nghiệm với các đơn vị tính khoảng cách khác nhau như khoảng cách Manhattan, Minkowski để xem sự thay đổi trong hiệu quả > của mô hình. 
> 0. Thoát chương trình.
> Nhập lựa chọn (1/2/3/0): 2
> Dữ liệu gốc:
> [[4.6 3.6 1.  0.2]
>  [5.7 4.4 1.5 0.4]
>  [6.7 3.1 4.4 1.4]
>  [4.8 3.4 1.6 0.2]
>  [4.4 3.2 1.3 0.2]
>  [6.3 2.5 5.  1.9]
>  [6.4 3.2 4.5 1.5]
>  [5.2 3.5 1.5 0.2]
>  [5.  3.6 1.4 0.2]
>  [5.2 4.1 1.5 0.1]
>  [5.8 2.7 5.1 1.9]
>  [6.  3.4 4.5 1.6]
>  [6.7 3.1 4.7 1.5]
>  [5.4 3.9 1.3 0.4]
>  [5.4 3.7 1.5 0.2]
>  [5.5 2.4 3.7 1. ]
>  [6.3 2.8 5.1 1.5]
>  [6.4 3.1 5.5 1.8]
>  [6.6 3.  4.4 1.4]
>  [7.2 3.6 6.1 2.5]
>  [5.7 2.9 4.2 1.3]
>  [7.6 3.  6.6 2.1]
>  [5.6 3.  4.5 1.5]
>  [5.1 3.5 1.4 0.2]
>  [7.7 2.8 6.7 2. ]
>  [5.8 2.7 4.1 1. ]
>  [5.2 3.4 1.4 0.2]
>  [5.  3.5 1.3 0.3]
>  [5.1 3.8 1.9 0.4]
>  [5.  2.  3.5 1. ]
>  [6.3 2.7 4.9 1.8]
>  [4.8 3.4 1.9 0.2]
>  [5.  3.  1.6 0.2]
>  [5.1 3.3 1.7 0.5]
>  [5.6 2.7 4.2 1.3]
>  [5.1 3.4 1.5 0.2]
>  [5.7 3.  4.2 1.2]
>  [7.7 3.8 6.7 2.2]
>  [4.6 3.2 1.4 0.2]
>  [6.2 2.9 4.3 1.3]
>  [5.7 2.5 5.  2. ]
>  [5.5 4.2 1.4 0.2]
>  [6.  3.  4.8 1.8]
>  [5.8 2.7 5.1 1.9]
>  [6.  2.2 4.  1. ]
>  [5.4 3.  4.5 1.5]
>  [6.2 3.4 5.4 2.3]
>  [5.5 2.3 4.  1.3]
>  [5.4 3.9 1.7 0.4]
>  [5.  2.3 3.3 1. ]
>  [6.4 2.7 5.3 1.9]
>  [5.  3.3 1.4 0.2]
>  [5.  3.2 1.2 0.2]
>  [5.5 2.4 3.8 1.1]
>  [6.7 3.  5.  1.7]
>  [4.9 3.1 1.5 0.2]
>  [5.8 2.8 5.1 2.4]
>  [5.  3.4 1.5 0.2]
>  [5.  3.5 1.6 0.6]
>  [5.9 3.2 4.8 1.8]
>  [5.1 2.5 3.  1.1]
>  [6.9 3.2 5.7 2.3]
>  [6.  2.7 5.1 1.6]
>  [6.1 2.6 5.6 1.4]
>  [7.7 3.  6.1 2.3]
>  [5.5 2.5 4.  1.3]
>  [4.4 2.9 1.4 0.2]
>  [4.3 3.  1.1 0.1]
>  [6.  2.2 5.  1.5]
>  [7.2 3.2 6.  1.8]
>  [4.6 3.1 1.5 0.2]
>  [5.1 3.5 1.4 0.3]
>  [4.4 3.  1.3 0.2]
>  [6.3 2.5 4.9 1.5]
>  [6.3 3.4 5.6 2.4]
>  [4.6 3.4 1.4 0.3]
>  [6.8 3.  5.5 2.1]
>  [6.3 3.3 6.  2.5]
>  [4.7 3.2 1.3 0.2]
>  [6.1 2.9 4.7 1.4]
>  [6.5 2.8 4.6 1.5]
>  [6.2 2.8 4.8 1.8]
>  [7.  3.2 4.7 1.4]
>  [6.4 3.2 5.3 2.3]
>  [5.1 3.8 1.6 0.2]
>  [6.9 3.1 5.4 2.1]
>  [5.9 3.  4.2 1.5]
>  [6.5 3.  5.2 2. ]
>  [5.7 2.6 3.5 1. ]
>  [5.2 2.7 3.9 1.4]
>  [6.1 3.  4.6 1.4]
>  [4.5 2.3 1.3 0.3]
>  [6.6 2.9 4.6 1.3]
>  [5.5 2.6 4.4 1.2]
>  [5.3 3.7 1.5 0.2]
>  [5.6 3.  4.1 1.3]
>  [7.3 2.9 6.3 1.8]
>  [6.7 3.3 5.7 2.1]
>  [5.1 3.7 1.5 0.4]
>  [4.9 2.4 3.3 1. ]
>  [6.7 3.3 5.7 2.5]
>  [7.2 3.  5.8 1.6]
>  [4.9 3.6 1.4 0.1]
>  [6.7 3.1 5.6 2.4]
>  [4.9 3.  1.4 0.2]
>  [6.9 3.1 4.9 1.5]
>  [7.4 2.8 6.1 1.9]
>  [6.3 2.9 5.6 1.8]
>  [5.7 2.8 4.1 1.3]
>  [6.5 3.  5.5 1.8]
>  [6.3 2.3 4.4 1.3]
>  [6.4 2.9 4.3 1.3]
>  [5.6 2.8 4.9 2. ]
>  [5.9 3.  5.1 1.8]
>  [5.4 3.4 1.7 0.2]
>  [6.1 2.8 4.  1.3]
>  [4.9 2.5 4.5 1.7]
>  [5.8 4.  1.2 0.2]
>  [5.8 2.6 4.  1.2]
>  [7.1 3.  5.9 2.1]]
> Dữ liệu sau khi chuẩn hóa:
> [[-1.47393679  1.20365799 -1.56253475 -1.31260282]
>  [-0.13307079  2.99237573 -1.27600637 -1.04563275]
>  [ 1.08589829  0.08570939  0.38585821  0.28921757]
>  [-1.23014297  0.75647855 -1.2187007  -1.31260282]
>  [-1.7177306   0.30929911 -1.39061772 -1.31260282]
>  [ 0.59831066 -1.25582892  0.72969227  0.95664273]
>  [ 0.72020757  0.30929911  0.44316389  0.4227026 ]
>  [-0.74255534  0.98006827 -1.27600637 -1.31260282]
>  [-0.98634915  1.20365799 -1.33331205 -1.31260282]
>  [-0.74255534  2.32160658 -1.27600637 -1.44608785]
>  [-0.01117388 -0.80864948  0.78699794  0.95664273]
>  [ 0.23261993  0.75647855  0.44316389  0.55618763]
>  [ 1.08589829  0.08570939  0.55777524  0.4227026 ]
>  [-0.49876152  1.87442714 -1.39061772 -1.04563275]
>  [-0.49876152  1.4272477  -1.27600637 -1.31260282]
>  [-0.37686461 -1.47941864 -0.01528151 -0.24472256]
>  [ 0.59831066 -0.58505976  0.78699794  0.4227026 ]
>  [ 0.72020757  0.08570939  1.01622064  0.8231577 ]
>  [ 0.96400139 -0.13788033  0.38585821  0.28921757]
>  [ 1.69538284  1.20365799  1.3600547   1.75755292]
>  [-0.13307079 -0.36147005  0.27124686  0.15573254]
>  [ 2.18297047 -0.13788033  1.64658307  1.22361279]
>  [-0.2549677  -0.13788033  0.44316389  0.4227026 ]
>  [-0.86445224  0.98006827 -1.33331205 -1.31260282]
>  [ 2.30486738 -0.58505976  1.70388875  1.09012776]
>  [-0.01117388 -0.80864948  0.21394119 -0.24472256]
>  [-0.74255534  0.75647855 -1.33331205 -1.31260282]
>  [-0.98634915  0.98006827 -1.39061772 -1.17911778]
>  [-0.86445224  1.65083742 -1.04678367 -1.04563275]
>  [-0.98634915 -2.37377751 -0.12989286 -0.24472256]
>  [ 0.59831066 -0.80864948  0.67238659  0.8231577 ]
>  [-1.23014297  0.75647855 -1.04678367 -1.31260282]
>  [-0.98634915 -0.13788033 -1.2187007  -1.31260282]
>  [-0.86445224  0.53288883 -1.16139502 -0.91214772]
>  [-0.2549677  -0.80864948  0.27124686  0.15573254]
>  [-0.86445224  0.75647855 -1.27600637 -1.31260282]
>  [-0.13307079 -0.13788033  0.27124686  0.02224751]
>  [ 2.30486738  1.65083742  1.70388875  1.35709783]
>  [-1.47393679  0.30929911 -1.33331205 -1.31260282]
>  [ 0.47641375 -0.36147005  0.32855254  0.15573254]
>  [-0.13307079 -1.25582892  0.72969227  1.09012776]
>  [-0.37686461  2.5451963  -1.33331205 -1.31260282]
>  [ 0.23261993 -0.13788033  0.61508092  0.8231577 ]
>  [-0.01117388 -0.80864948  0.78699794  0.95664273]
>  [ 0.23261993 -1.92659808  0.15663551 -0.24472256]
>  [-0.49876152 -0.13788033  0.44316389  0.4227026 ]
>  [ 0.47641375  0.75647855  0.95891497  1.49058286]
>  [-0.37686461 -1.70300836  0.15663551  0.15573254]
>  [-0.49876152  1.87442714 -1.16139502 -1.04563275]
>  [-0.98634915 -1.70300836 -0.24450422 -0.24472256]
>  [ 0.72020757 -0.80864948  0.90160929  0.95664273]
>  [-0.98634915  0.53288883 -1.33331205 -1.31260282]
>  [-0.98634915  0.30929911 -1.4479234  -1.31260282]
>  [-0.37686461 -1.47941864  0.04202416 -0.11123753]
>  [ 1.08589829 -0.13788033  0.72969227  0.68967267]
>  [-1.10824606  0.08570939 -1.27600637 -1.31260282]
>  [-0.01117388 -0.58505976  0.78699794  1.62406789]
>  [-0.98634915  0.75647855 -1.27600637 -1.31260282]
>  [-0.98634915  0.98006827 -1.2187007  -0.77866269]
>  [ 0.11072303  0.30929911  0.61508092  0.8231577 ]
>  [-0.86445224 -1.25582892 -0.41642124 -0.11123753]
>  [ 1.32969211  0.30929911  1.130832    1.49058286]
>  [ 0.23261993 -0.80864948  0.78699794  0.55618763]
>  [ 0.35451684 -1.0322392   1.07352632  0.28921757]
>  [ 2.30486738 -0.13788033  1.3600547   1.49058286]
>  [-0.37686461 -1.25582892  0.15663551  0.15573254]
>  [-1.7177306  -0.36147005 -1.33331205 -1.31260282]
>  [-1.83962751 -0.13788033 -1.50522907 -1.44608785]
>  [ 0.23261993 -1.92659808  0.72969227  0.4227026 ]
>  [ 1.69538284  0.30929911  1.30274902  0.8231577 ]
>  [-1.47393679  0.08570939 -1.27600637 -1.31260282]
>  [-0.86445224  0.98006827 -1.33331205 -1.17911778]
>  [-1.7177306  -0.13788033 -1.39061772 -1.31260282]
>  [ 0.59831066 -1.25582892  0.67238659  0.4227026 ]
>  [ 0.59831066  0.75647855  1.07352632  1.62406789]
>  [-1.47393679  0.75647855 -1.33331205 -1.17911778]
>  [ 1.2077952  -0.13788033  1.01622064  1.22361279]
>  [ 0.59831066  0.53288883  1.30274902  1.75755292]
>  [-1.35203988  0.30929911 -1.39061772 -1.31260282]
>  [ 0.35451684 -0.36147005  0.55777524  0.28921757]
>  [ 0.84210448 -0.58505976  0.50046957  0.4227026 ]
>  [ 0.47641375 -0.58505976  0.61508092  0.8231577 ]
>  [ 1.45158902  0.30929911  0.55777524  0.28921757]
>  [ 0.72020757  0.30929911  0.90160929  1.49058286]
>  [-0.86445224  1.65083742 -1.2187007  -1.31260282]
>  [ 1.32969211  0.08570939  0.95891497  1.22361279]
>  [ 0.11072303 -0.13788033  0.27124686  0.4227026 ]
>  [ 0.84210448 -0.13788033  0.84430362  1.09012776]
>  [-0.13307079 -1.0322392  -0.12989286 -0.24472256]
>  [-0.74255534 -0.80864948  0.09932984  0.28921757]
>  [ 0.35451684 -0.13788033  0.50046957  0.28921757]
>  [-1.5958337  -1.70300836 -1.39061772 -1.17911778]
>  [ 0.96400139 -0.36147005  0.50046957  0.15573254]
>  [-0.37686461 -1.0322392   0.38585821  0.02224751]
>  [-0.62065843  1.4272477  -1.27600637 -1.31260282]
>  [-0.2549677  -0.13788033  0.21394119  0.15573254]
>  [ 1.81727975 -0.36147005  1.47466605  0.8231577 ]
>  [ 1.08589829  0.53288883  1.130832    1.22361279]
>  [-0.86445224  1.4272477  -1.27600637 -1.04563275]
>  [-1.10824606 -1.47941864 -0.24450422 -0.24472256]
>  [ 1.08589829  0.53288883  1.130832    1.75755292]
>  [ 1.69538284 -0.13788033  1.18813767  0.55618763]
>  [-1.10824606  1.20365799 -1.33331205 -1.44608785]
>  [ 1.08589829  0.08570939  1.07352632  1.62406789]
>  [-1.10824606 -0.13788033 -1.33331205 -1.31260282]
>  [ 1.32969211  0.08570939  0.67238659  0.4227026 ]
>  [ 1.93917666 -0.58505976  1.3600547   0.95664273]
>  [ 0.59831066 -0.36147005  1.07352632  0.8231577 ]
>  [-0.13307079 -0.58505976  0.21394119  0.15573254]
>  [ 0.84210448 -0.13788033  1.01622064  0.8231577 ]
>  [ 0.59831066 -1.70300836  0.38585821  0.15573254]
>  [ 0.72020757 -0.36147005  0.32855254  0.15573254]
>  [-0.2549677  -0.58505976  0.67238659  1.09012776]
>  [ 0.11072303 -0.13788033  0.78699794  0.8231577 ]
>  [-0.49876152  0.75647855 -1.16139502 -1.31260282]
>  [ 0.35451684 -0.58505976  0.15663551  0.15573254]
>  [-1.10824606 -1.25582892  0.44316389  0.68967267]
>  [-0.01117388  2.09801686 -1.4479234  -1.31260282]
>  [-0.01117388 -1.0322392   0.15663551  0.02224751]
>  [ 1.57348593 -0.13788033  1.24544335  1.22361279]]
> Độ chính xác của mô hình KNN sau khi chuẩn hóa: 1.00
> Ma trận nhầm lẫn:
> [[10  0  0]
>  [ 0  9  0]
>  [ 0  0 11]]
> Báo cáo phân loại:
>               precision    recall  f1-score   support
> 
>            0       1.00      1.00      1.00        10
>            1       1.00      1.00      1.00         9
>            2       1.00      1.00      1.00        11
> 
>     accuracy                           1.00        30
>    macro avg       1.00      1.00      1.00        30
> weighted avg       1.00      1.00      1.00        30
> 
> 
> Chọn bài tập để thực hiện:
> 1. Thực nghiệm với các giá trị K khác nhau để tìm ra giá trị K tối ưu. 
> 2. Chuẩn hóa dữ liệu đầu vào để tránh ảnh hưởng của các đặc trưng có đơn vị hoặc phạm vi khác nhau.
> 3. Thực nghiệm với các đơn vị tính khoảng cách khác nhau như khoảng cách Manhattan, Minkowski để xem sự thay đổi trong hiệu quả > của mô hình. 
> 0. Thoát chương trình.
> Nhập lựa chọn (1/2/3/0): 3
> 
> Sử dụng khoảng cách: euclidean
> Độ chính xác của mô hình KNN với K=3 và khoảng cách euclidean: 1.00
> Ma trận nhầm lẫn:
> [[10  0  0]
>  [ 0  9  0]
>  [ 0  0 11]]
> Báo cáo phân loại:
>               precision    recall  f1-score   support
> 
>            0       1.00      1.00      1.00        10
>            1       1.00      1.00      1.00         9
>            2       1.00      1.00      1.00        11
> 
>     accuracy                           1.00        30
>    macro avg       1.00      1.00      1.00        30
> weighted avg       1.00      1.00      1.00        30
> 
> 
> Sử dụng khoảng cách: manhattan
> Độ chính xác của mô hình KNN với K=3 và khoảng cách manhattan: 1.00
> Ma trận nhầm lẫn:
> [[10  0  0]
>  [ 0  9  0]
>  [ 0  0 11]]
> Báo cáo phân loại:
>               precision    recall  f1-score   support
> 
>            0       1.00      1.00      1.00        10
>            1       1.00      1.00      1.00         9
>            2       1.00      1.00      1.00        11
> 
>     accuracy                           1.00        30
>    macro avg       1.00      1.00      1.00        30
> weighted avg       1.00      1.00      1.00        30
> 
> 
> Sử dụng khoảng cách: minkowski
> Độ chính xác của mô hình KNN với K=3 và khoảng cách minkowski: 1.00
> Ma trận nhầm lẫn:
> [[10  0  0]
>  [ 0  9  0]
>  [ 0  0 11]]
> Báo cáo phân loại:
>               precision    recall  f1-score   support
> 
>            0       1.00      1.00      1.00        10
>            1       1.00      1.00      1.00         9
>            2       1.00      1.00      1.00        11
> 
>     accuracy                           1.00        30
>    macro avg       1.00      1.00      1.00        30
> weighted avg       1.00      1.00      1.00        30
> 
> 
> Chọn bài tập để thực hiện:
> 1. Thực nghiệm với các giá trị K khác nhau để tìm ra giá trị K tối ưu. 
> 2. Chuẩn hóa dữ liệu đầu vào để tránh ảnh hưởng của các đặc trưng có đơn vị hoặc phạm vi khác nhau.
> 3. Thực nghiệm với các đơn vị tính khoảng cách khác nhau như khoảng cách Manhattan, Minkowski để xem sự thay đổi trong hiệu quả > của mô hình. 
> 0. Thoát chương trình.
> Nhập lựa chọn (1/2/3/0): 0
> Thoát chương trình.
> PS C:\Users\LENOVO\Desktop\TH_HocMay> 

## Bài 2.Thuật toán KNN với tập dữ liệu giá nhà 
Mô tả: Sử dụng KNN (dạng hồi quy) để dự đoán giá nhà trên tập dữ liệu Boston Housing. 
Yêu cầu: 
    1. Tải tập dữ liệu Boston Housing. 
    2. Phân chia dữ liệu thành tập huấn luyện và tập kiểm tra. 
    3. Chuẩn hóa dữ liệu để các đặc trưng ở cùng một khoảng giá trị. 
    4. Áp dụng KNN Regressor với các giá trị k khác nhau (ví dụ: 3, 5, 7, 9). 
    5. Tính toán các chỉ số MSE (Mean Squared Error) và R² score để đánh giá hiệu quả mô hình cho từng giá trị của k. 

Code làm: [Bài 2](/Lab2/BaiTapTaiLop/Bai2.py)
thì bộ dữ liệu nằm ở đường link: [dataset boston housing in Kaggle](https://www.kaggle.com/datasets/altavish/boston-housing-dataset)

kết quả:

> K= 3 | MSE: 18.9435 | R^2: 0.7417
> K= 5 | MSE: 21.9281 | R^2: 0.7010
> K= 7 | MSE: 22.9940 | R^2: 0.6864
> K= 9 | MSE: 24.2730 | R^2: 0.6690
> K=11 | MSE: 24.5568 | R^2: 0.6651

## Bài 3. Sử dụng thuật toán SVM xây dựng lại mô hình phân lớp hoa với bộ dữ liệu hoa Iris. Chú ý thực nghiệm với nhiều cách chia dữ liệu khác nhau, so sánh đánh giá kết quả đạt được của mỗi cách chia dữ liệu trên bộ dữ liệu này.

Code làm: [Bài 3](/Lab2/BaiTapTaiLop/Bai3.py)

kết quả:

> với 0.2 độ chính xác là 1.00 = 100%
> với 0.3 độ chính xác là 1.00 = 100%
> với 0.4 độ chính xác là 0.98 = 98%
> với 0.5 độ chính xác là 0.99 = 99%
> với 0.6 độ chính xác là 0.97 = 97%

## Bài 4: Thực hiện lại bài 2 với thuật toán SVM dạng hồi quy (SVR trường hợp phân lớp là SVC) với kernel là linear và rbf. 

Code làm: [Bài 4](/Lab2/BaiTapTaiLop/Bai4.py)

Kết quả:

>       CRIM    ZN  INDUS  CHAS    NOX     RM   AGE     DIS  RAD  TAX  PTRATIO       B  LSTAT MEDV
> 0  0.00632  18.0   2.31   0.0  0.538  6.575  65.2  4.0900    1  296     15.3  396.90   4.98  > 24.0
> 1  0.02731   0.0   7.07   0.0  0.469  6.421  78.9  4.9671    2  242     17.8  396.90   9.14  > 21.6
> 2  0.02729   0.0   7.07   0.0  0.469  7.185  61.1  4.9671    2  242     17.8  392.83   4.03  > 34.7
> 3  0.03237   0.0   2.18   0.0  0.458  6.998  45.8  6.0622    3  222     18.7  394.63   2.94  > 33.4
> 4  0.06905   0.0   2.18   0.0  0.458  7.147  54.2  6.0622    3  222     18.7  396.90    NaN  > 36.2
> Chọn thuật toán (1: SVR, 2: SVC, 0: Thoát): 2
> Kết quả của thuật toán SVC:
> Vui lòng nhập một số nguyên.
> Chọn thuật toán (1: SVR, 2: SVC, 0: Thoát): 0
> Thoát chương trình.