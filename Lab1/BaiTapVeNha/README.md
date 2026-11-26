# BÁO CÁO BÀI TẬP VỀ NHÀ - LAB 1: HỒI QUY (REGRESSION)

Tài liệu này tổng hợp phân tích, kết quả chạy và nhận xét chi tiết cho 3 bài tập về nhà theo yêu cầu trong mục **IV. Bài tập về nhà** của tài liệu `Tuan1_Regression.pdf`.

---

# 1. Bài 1: Thay đổi điều kiện sinh dữ liệu & khảo sát độ nhiễu

### [Xem mã nguồn chi tiết tại file Bai1.py](./Bai1.py)

Ở bài tập tại lớp, mô hình Hồi quy tuyến tính được xây dựng trên dữ liệu giả định với độ nhiễu cố định. Đối với bài tập về nhà, ta tiến hành khảo sát toàn diện sự biến thiên của mô hình khi thay đổi các điều kiện sinh dữ liệu.

Phương trình giả định ban đầu:
$$\text{Giá bán} = 25 \times \text{Diện tích} + 100 + \epsilon \quad (\text{với } \epsilon \sim \mathcal{N}(0, \sigma^2))$$

---

### Thí nghiệm 1: Khảo sát ảnh hưởng khi tăng dần độ lệch chuẩn của nhiễu ($\sigma$)

Khảo sát với 6 mức độ nhiễu khác nhau: $\sigma \in [0, 50, 150, 300, 600, 1000]$ trên 500 mẫu dữ liệu:

| Mức nhiễu ($\sigma$) | Trọng số $w_1$ (Thực tế: 25) | Hệ số chặn $w_0$ (Thực tế: 100) | MSE | RMSE (Triệu VND) | $R^2$ Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0 (Không nhiễu)** | 25.00 | 100.00 | 0.00 | 0.00 | **1.0000 (100%)** |
| **50 (Nhiễu thấp)** | 25.09 | 92.28 | 2,118.59 | 46.03 | **0.9986 (99.86%)** |
| **150 (Nhiễu vừa)** | 25.15 | 94.45 | 21,927.22 | 148.08 | **0.9857 (98.57%)** |
| **300 (Nhiễu chuẩn lớp)** | 25.13 | 99.20 | 80,149.94 | 283.11 | **0.9520 (95.20%)** |
| **600 (Nhiễu cao)** | 24.91 | 97.00 | 382,657.51 | 618.59 | **0.7988 (79.88%)** |
| **1000 (Nhiễu cực lớn)** | 24.50 | 155.85 | 1,283,797.97 | 1,133.05 | **0.5735 (57.35%)** |

**Nhận xét & Rút ra quy luật:**
- Khi $\sigma = 0$ (dữ liệu lý tưởng, không có nhiễu), mô hình khớp 100% với $R^2 = 1.0000$ và $MSE = 0.0$, tìm lại chính xác $w_1 = 25$ và $w_0 = 100$.
- Khi độ nhiễu tăng dần ($\sigma$ từ $50 \to 1000$):
  + Sai số toàn phương trung bình $MSE$ tăng rất nhanh theo cấp số nhân (tỉ lệ thuận với phương sai nhiễu $\sigma^2$).
  + Hệ số xác định $R^2$ Score giảm mạnh từ $1.00$ xuống còn $0.57$.
  + Mặc dù dữ liệu bị phân tán mạnh quanh đường thẳng hồi quy, trọng số $w_1$ vẫn dao động rất sát giá trị thực $25$ (dao động từ $24.50$ đến $25.15$). Điều này phản ánh tính chất **ước lượng không chệch (unbiased estimator)** của phương pháp Bình phương tối thiểu (OLS).

---

### Thí nghiệm 2: Khảo sát ảnh hưởng của số lượng mẫu ($N$) khi giữ nguyên độ nhiễu ($\sigma = 300$)

| Số lượng mẫu ($N$) | Mẫu Train / Test | Trọng số $w_1$ | Hệ số chặn $w_0$ | MSE | $R^2$ Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **20** | 16 / 4 | 24.21 | 79.76 | 136,459.69 | 0.8989 |
| **50** | 40 / 10 | 24.85 | 47.91 | 167,167.49 | 0.8771 |
| **100** | 80 / 20 | 24.19 | 190.79 | 61,612.19 | 0.9469 |
| **500** | 400 / 100 | 24.52 | 194.21 | 96,719.64 | 0.9413 |
| **1000** | 800 / 200 | 24.91 | 110.40 | 76,653.99 | 0.9550 |
| **5000** | 4000 / 1000 | **25.01** | **99.64** | 93,831.47 | 0.9388 |

**Nhận xét:**
- Khi cỡ mẫu nhỏ ($N = 20, 50$), ước lượng tham số $w_0, w_1$ có phương sai lớn, dễ bị sai lệch so với giá trị thực tế.
- Khi cỡ mẫu tăng lớn ($N = 1000 \to 5000$), tham số hội tụ cực kỳ chuẩn xác về giá trị thực $w_1 \approx 25.01$ và $w_0 \approx 99.64$ (Minh chứng cho Luật số lớn trong Thống kê học máy).

---

### Thí nghiệm 3: Khảo sát tác động của điểm dị biệt (Outliers)

- Khi chèn chỉ 5 điểm ngoại lai bất thường vào 100 mẫu dữ liệu:
  + Mô hình sạch: $y = 24.62x + 133.00$ với $R^2 = 0.9896$
  + Mô hình có Outliers: $y = 24.11x + 283.50$ với $R^2 = 0.4677$
- **Kết luận:** Hồi quy tuyến tính cực kỳ nhạy cảm với các điểm ngoại lai. Các ngoại lai làm lệch đường hồi quy và kéo tụt độ tin cậy $R^2$.

---

# 2. Bài 2: Đổi ngưỡng dự đoán xác suất trong Logistic Regression

### [Xem mã nguồn chi tiết tại file Bai2.py](./Bai2.py)

Trong bài toán hồi quy Logistic dự đoán khả năng mắc bệnh theo chỉ số BMI:
Mặc định trong hàm `model.predict()`, scikit-learn sử dụng **ngưỡng cắt (Decision Threshold) $\tau = 0.5$**:
$$\hat{y} = \begin{cases} 1 & \text{nếu } P(y=1|X) \ge 0.5 \\ 0 & \text{nếu } P(y=1|X) < 0.5 \end{cases}$$

Ở bài tập này, ta tiến hành khảo sát và thay đổi ngưỡng $\tau \in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]$.

---

### Bảng tổng hợp kết quả chạy thực nghiệm trên tập kiểm tra:

| Ngưỡng ($\tau$) | TP (Trúng bệnh) | FP (Báo nhầm) | TN (Trúng khỏe) | FN (Bỏ sót) | Accuracy | Precision | Recall (Độ nhạy) | Specificity | F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.2** | 41 | 17 | 16 | 1 | 76.00% | 70.69% | **97.62%** | 48.48% | 0.8200 |
| **0.3** | 40 | 12 | 21 | 2 | 81.33% | 76.92% | **95.24%** | 63.64% | 0.8511 |
| **0.4** | 38 | 9 | 24 | 4 | 82.67% | 80.85% | 90.48% | 72.73% | 0.8539 |
| **0.5 (Mặc định)** | 37 | 6 | 27 | 5 | **85.33%** | **86.05%** | **88.10%** | **81.82%** | **0.8706** |
| **0.6** | 37 | 6 | 27 | 5 | 85.33% | 86.05% | 88.10% | 81.82% | 0.8706 |
| **0.7** | 35 | 3 | 30 | 7 | **86.67%** | **92.11%** | **83.33%** | **90.91%** | **0.8750** |
| **0.8** | 30 | 1 | 32 | 12 | 82.67% | **96.77%** | 71.43% | 96.97% | 0.8219 |

---

### Phân tích chuyên sâu & Ý nghĩa thực tiễn:

1. **Khi TĂNG ngưỡng xác suất ($\tau = 0.5 \to 0.7 \to 0.8$):**
   - Tiêu chí chẩn đoán trở nên khắt khe và thận trọng hơn.
   - Số ca báo động nhầm (False Positives - FP) giảm từ $6$ xuống chỉ còn $1$ ca $\to$ **Precision tăng vọt từ $86.05\%$ lên $96.77\%$**.
   - Tuy nhiên, số ca bỏ sót bệnh (False Negatives - FN) tăng từ $5$ lên $12$ ca $\to$ **Recall giảm sâu từ $88.10\%$ xuống $71.43\%$**.
   - *Ý nghĩa:* Phù hợp với các bài toán có chi phí báo sai quá lớn (ví dụ: bộ lọc Spam email tránh xóa nhầm thư quan trọng, hoặc hệ thống phê duyệt tự động khoản vay ngân hàng).

2. **Khi GIẢM ngưỡng xác suất ($\tau = 0.5 \to 0.3 \to 0.2$):**
   - Mô hình trở nên cực kỳ nhạy cảm với các dấu hiệu bệnh.
   - Số ca bỏ sót bệnh nhân (FN) giảm mạnh xuống chỉ còn $1 - 2$ ca $\to$ **Recall tăng vọt lên $95.24\% - 97.62\%$** (gần như phát hiện toàn bộ người mắc bệnh).
   - Đổi lại, số người khỏe mạnh bị báo nhầm (FP) tăng lên ($12 - 17$ ca) $\to$ **Precision giảm xuống $70.69\%$**.
   - *Ý nghĩa Y tế:* Trong y khoa lâm sàng (tầm soát ung thư, bệnh tim mạch, dịch bệnh truyền nhiễm), việc **bỏ sót 1 bệnh nhân (FN)** nguy hiểm hơn rất nhiều so với việc cảnh báo nhầm (FP). Do đó, các bác sĩ và chuyên gia dữ liệu luôn **chủ động hạ ngưỡng ($\tau \approx 0.3 - 0.4$)** để ưu tiên Recall cao nhất, sau đó mới cho làm thêm xét nghiệm chuyên sâu.

---

# 3. Bài 3: Hồi quy tuyến tính với tập dữ liệu giá nhà ở (Boston Housing)

### [Xem mã nguồn chi tiết tại file Bai3.py](./Bai3.py)
### [Xem bộ dữ liệu lưu trữ cục bộ tại dataset_Bai3/BostonHousing.csv](./dataset_Bai3/BostonHousing.csv)

Bộ dữ liệu Boston Housing chứa thông tin về 506 khu vực ngoại ô Boston với 13 biến độc lập dự đoán giá nhà trung bình (`MEDV` - tính bằng nghìn USD: $1,000).

---

### 3.1. Thử nghiệm Hồi quy đơn biến (Dựa trên số phòng `RM`)
- Sử dụng đặc trưng có tương quan thuận chiều mạnh nhất: `RM` (Average Number of Rooms per Dwelling).
- **Phương trình hồi quy đơn biến:**
  $$\text{MEDV} = 9.35 \times \text{RM} - 36.25$$
- **Chỉ số đánh giá:**
  + $MSE = 46.1448$
  + $R^2 \text{ Score} = 0.3708 \ (37.08\%)$

---

### 3.2. Huấn luyện Hồi quy đa biến (Toàn bộ 13 đặc trưng)
- Dữ liệu được chia: 80% Huấn luyện (404 mẫu) và 20% Kiểm tra (102 mẫu) với `random_state=42`.
- **Hệ số chặn ($w_0$ - Intercept):** `30.2468`

**Bảng hệ số hồi quy (Trọng số $w$ của các đặc trưng):**

| Đặc trưng | Ý nghĩa thuộc tính | Hệ số hồi quy ($w$) | Chiều tác động |
| :--- | :--- | :---: | :---: |
| **RM** | Số phòng ngủ trung bình trên mỗi căn hộ | **+4.4388** | Thuận (+) rất mạnh |
| **CHAS** | Cận kề sông Charles (= 1 nếu ven sông) | **+2.7844** | Thuận (+) |
| **RAD** | Chỉ số tiếp cận mạng lưới xa lộ giao thông | **+0.2624** | Thuận (+) |
| **INDUS** | Tỷ lệ đất kinh doanh công nghiệp phi bán lẻ | **+0.0404** | Thuận (+) |
| **ZN** | Tỷ lệ đất ở quy hoạch lô đất rộng | **+0.0301** | Thuận (+) |
| **B** | Tỷ lệ cư dân theo điều tra nhân khẩu học | **+0.0124** | Thuận (+) nhẹ |
| **AGE** | Tỷ lệ nhà cổ xây trước năm 1940 | **-0.0063** | Nghịch (-) nhẹ |
| **TAX** | Mức thuế suất tài sản toàn giá trị | **-0.0106** | Nghịch (-) nhẹ |
| **CRIM** | Tỷ lệ tội phạm tính theo đầu người | **-0.1131** | Nghịch (-) |
| **LSTAT** | Tỷ lệ dân số thuộc tầng lớp thu nhập thấp | **-0.5086** | Nghịch (-) mạnh |
| **PTRATIO**| Tỷ lệ học sinh / giáo viên (chất lượng trường) | **-0.9155** | Nghịch (-) mạnh |
| **DIS** | Khoảng cách đến 5 trung tâm việc làm chính | **-1.4479** | Nghịch (-) mạnh |
| **NOX** | Nồng độ khí ô nhiễm Oxit Nitric (phần 10 triệu) | **-17.2026** | Nghịch (-) cực mạnh |

---

### 3.3. Đánh giá độ chính xác của mô hình đa biến trên tập Kiểm tra (Test Set)

| Chỉ số đánh giá | Giá trị | Giải thích |
| :--- | :---: | :--- |
| **Mean Squared Error (MSE)** | **24.2911** | Giảm gần một nửa so với mô hình đơn biến ($46.14 \to 24.29$) |
| **Root Mean Squared Error (RMSE)** | **4.9286** | Sai số trung bình khoảng **$4,929 USD** cho mỗi căn nhà |
| **Mean Absolute Error (MAE)** | **3.1891** | Độ lệch tuyệt đối trung bình khoảng **$3,189 USD** |
| **$R^2$ Score (Hệ số xác định)** | **0.6688 (66.88%)** | Tăng vọt từ $37.08\%$ lên gần $67\%$, giải thích tốt phần lớn phương sai giá nhà |

**Thử nghiệm dự đoán căn hộ mẫu đầu tiên trong tập Test:**
- Giá thực tế: **\$23,600** ($23.60$)
- Giá mô hình dự đoán: **\$28,997** ($29.00$)
- Độ chênh lệch: **\$5,397** (hoàn toàn nằm trong khoảng phương sai chấp nhận được)

---

# 4. Tóm tắt kết luận toàn bộ Lab 1

1. **Về Hồi quy tuyến tính (Linear Regression):**
   - Đạt hiệu quả cao khi mối liên hệ giữa các biến có tính chất tuyến tính.
   - Dễ diễn giải trọng số: Mỗi đơn vị tăng thêm của đặc trưng sẽ đóng góp $w_i$ vào giá trị dự đoán.
   - Nhạy cảm với độ nhiễu lớn và các điểm ngoại lai (Outliers), do đó cần loại bỏ ngoại lai trong bước tiền xử lý.
   - Mô hình đa biến cho độ chính xác vượt trội hơn hẳn so với đơn biến.

2. **Về Hồi quy Logistic (Logistic Regression) & Ngưỡng cắt:**
   - Ngưỡng mặc định $0.5$ chỉ là một điểm cân bằng toán học, không phải lúc nào cũng tối ưu trong thực tế.
   - Trong ứng dụng thực tiễn, việc điều chỉnh ngưỡng xác suất cho phép kiểm soát sự đánh đổi giữa **Precision** và **Recall**, tối ưu hóa quyết định kinh doanh hoặc giảm thiểu rủi ro y tế/tài chính.
