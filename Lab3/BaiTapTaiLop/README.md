# Bài tập mẫu
## Bài tập mẫu 1

Một thuật toán phân loại trong học máy, dựa trên Định lý Bayes, được áp dụng rộng rãi
trong các bài toán phân loại văn bản, nhận dạng email spam, phân loại cảm xúc, và nhiều lĩnh
vực khác. Điểm đặc biệt của Naïve Bayes là giả định rằng các đặc trưng (features) của dữ liệu
là độc lập với nhau, tức là giả định "naïve" có thể hiểu là ngây thơ.
Nguyên lý hoạt động:
- Naïve Bayes được huấn luyện bằng cách tính toán các xác suất tiên nghiệm P(y) và
xác suất có điều kiện P(xi∣y) cho từng nhãn và từng đặc trưng từ dữ liệu huấn luyện.
- Khi có một mẫu dữ liệu mới, thuật toán tính toán xác suất posterior P(y∣x) cho từng
nhãn và chọn nhãn có xác suất cao nhất làm dự đoán.
Các loại Naïve Bayes: Có ba loại thuật toán Naïve Bayes phổ biến, dựa trên cách tính xác
suất của từng đặc trưng:
- Multinomial Naïve Bayes: Thường dùng cho dữ liệu đếm như số lần xuất hiện
của các từ trong văn bản. Phù hợp với phân loại văn bản.
- Bernoulli Naïve Bayes: Dùng cho dữ liệu nhị phân (0 hoặc 1), như có hoặc không
có một từ nào đó trong văn bản.
- Gaussian Naïve Bayes: Dùng cho các đặc trưng liên tục và giả định chúng phân
phối theo phân phối chuẩn (Gaussian distribution). Phù hợp với dữ liệu số.
Ví dụ minh họa: Phân loại loài hoa Iris bằng Naïve Bayes, tập dữ liệu Iris (có thể lấy từ thư
viện sklearn hoặc Kaggle).
Dữ liệu: Tập dữ liệu Iris gồm có 150 mẫu với 4 đặc trưng
Chiều dài đài hoa (sepal length)
Chiều rộng đài hoa (sepal width)
Chiều dài cánh hoa (petal length)
Chiều rộng cánh hoa (petal width)
Mỗi mẫu thuộc về một trong ba loài (3 loại): Setosa, Versicolor, hoặc Virginica.

Code làm [Bài 1 về naive bayes](./BaiTapMau1.py)

## Bài tập mẫu 2

Một trong những thuật toán phổ biến trong học máy, được dùng để giải quyết các bài
toán phân loại và hồi quy. Cây quyết định mô phỏng quá trình ra quyết định của con người,
dựa trên các điều kiện và quy tắc để đưa ra một dự đoán cho mỗi đầu vào.
Các thành phần chính của Decision Tree:
- Nút gốc (Root node): nút đầu tiên trong cây, nơi bắt đầu quá trình ra quyết định.
- Nút trung gian (Internal nodes): các nút kiểm tra điều kiện trên các đặc trưng để
phân chia dữ liệu.
- Nút lá (Leaf nodes): các nút cuối cùng, chứa kết quả phân loại hoặc giá trị dự đoán
trong hồi quy.
Xây dựng Decision Tree gồm các bước:
- Chọn điều kiện phân chia tốt nhất tại mỗi nút: Dựa trên các thước đo để đánh giá
mức độ thuần nhất của dữ liệu sau khi phân chia.
- Phân chia dữ liệu: Sử dụng điều kiện phân chia tốt nhất để chia dữ liệu tại nút hiện
tại thành các nhánh con.
- Lặp lại quá trình phân chia: Đối với các nút con, quá trình này được lặp lại đệ quy
cho đến khi đạt điều kiện dừng.
Các thước đo phổ biến trong Decision Tree:
- Gini Impurity: Đo mức độ hỗn tạp của một tập dữ liệu. Công thức tính Gini cho
một nút với K lớp là:
![](./images/Hinh1.png)
Trong đó, pi là xác suất của lớp iii trong nút đó. Giá trị Gini càng thấp, dữ liệu càng
thuần nhất.

- Entropy và Information Gain: Dựa trên lý thuyết thông tin, entropy đo lường sự
hỗn tạp của dữ liệu tại một nút. Information Gain (IG) là sự giảm entropy khi phân
chia dữ liệu. Công thức tính entropy là:
![](./images/Hinh2.png)
Information Gain là hiệu giữa entropy trước và sau khi phân chia. IG cao nghĩa là
phân chia hiệu quả.
Điều kiện dừng xây dựng cây (cần chú ý):
- Độ sâu của cây đạt mức tối đa cho phép.
- Số lượng mẫu trong nút nhỏ hơn ngưỡng tối thiểu.
- Mức độ thuần nhất của dữ liệu trong nút đã đủ cao (ví dụ: Gini impurity hoặc
entropy nhỏ hơn ngưỡng định trước).
Ví dụ: sử dụng thuật toán Decision Tree để phân loại dữ liệu Iris.

Code làm [Bài 2 về Decision Tree với cách phân là Gini](../BaiTapTaiLop/BaiTapMau2.py)

# Bài tập tại lớp
## Bài tập 1
Bài 1. Thực nghiệm lại code mẫu Naïve Bayes với các yêu cầu:

1. Thực nghiệm với các thuật toán Multinomial Naïve Bayes, Bernoulli Naïve Bayes cho
đánh giá?
2. Thực nghiệm lại code mẫu với các cách chia dữ liệu khác nhau, so sánh các kết quả về7
độ chính xác (Accuracy) đạt được.

Bài làm:
1. Đường link lấy dataset: [Đường dẫn](https://www.kaggle.com/code/peimandaii/bank-marketing?select=bank-additional-full.csv)
2. Dataset đã tải về nằm ở cấu trúc thư mục: dataset/bank-additional-full.csv
3. Kết quả ở code làm: [Code bài tập tại lớp 1](../BaiTapTaiLop/Bai1.py)

Kết quả:
với 70% train và 30% test:
Gauss: Độ chính xác: 85.01%
Multi: Độ chính xác: 88.80%
Bernouli: Độ chính xác: 88.06%

Với 80% train và 20 % test:
Gauss: Độ chính xác: 85.06%
Multi: Độ chính xác: 88.70%
Bernouli: Độ chính xác: 87.65%

## Bài tập 2
Bài 2. Phân loại email spam với Naïve Bayes
Mục tiêu: Sử dụng Naïve Bayes để phân loại email thành thư rác (spam) hoặc không phải thư rác (not spam) dựa trên nội dung của email.
Dữ liệu: sử dụng bộ dữ liệu Spam Collection (hoặc có thể tìm bộ dữ liệu tương tự trên Kaggle), trong đó: Mỗi email có nhãn "spam" hoặc "ham" (not spam). Email có các từ khóa hoặc câu chứa thông tin quyết định email đó có phải là spam không.

Bài làm:
1. Đường link lấy dataset: [Đường dẫn](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset?select=spam.csv)
2. Dataset đã tải về nằm ở cấu trúc thư mục: dataset/spam.csv
3. Kết quả ở code làm: [Code bài tập tại lớp 2](../BaiTapTaiLop/Bai2.py)

Kết quả:
1. Gauss: Độ chính xác 88.61%
2. Multi: Độ chính xác 97.40% (văn bản thì Multinomial tốt hơn gaussian)

## Bài tập 3
Bài 3. Phân loại dữ liệu về bệnh tiểu đường với Naive Bayes
Mô tả: Sử dụng Naive Bayes để dự đoán bệnh tiểu đường trên tập dữ liệu Diabetes.
Yêu cầu:
1. Tải tập dữ liệu Diabetes từ sklearn.datasets (có thể chọn từ nguồn khác).
2. Phân chia dữ liệu thành tập huấn luyện và tập kiểm tra.
3. Áp dụng Gaussian Naive Bayes để huấn luyện mô hình và đánh giá trên tập kiểm tra.
4. Tính toán các chỉ số Accuracy, Precision, Recall, và F1-score.

Bài làm
1. Dataset nằm trong thư viện sklearn.datasets (load_diabetes)
2. Kết quả ở code làm: [Code bài tập tại lớp 3](../BaiTapTaiLop/Bai3.py)

kết quả:
Accuracy: 81.95%
Precision: 81.94%
Recall: 81.95%
F1 Score: 81.93%

## Bài tập 4
Bài 4. Thực nghiệm lại code mẫu Decision Tree với các cách chia dữ liệu khác nhau, so sánh các kết quả về độ chính xác (Accuracy) đạt được.

Bài làm:
làm từ code mẫu: [code mẫu](../BaiTapTaiLop/BaiTapMau2.py)

code làm: [Code bài tập tại lớp 4](../BaiTapTaiLop/Bai4.py)

kết quả:
chạy thử các'0.1', '0.2', '0.3', '0.4', '0.5'
và kết luận là:
Mô hình tốt nhất có độ chính xác: 100.00% với cách chia dữ liệu: 0.1