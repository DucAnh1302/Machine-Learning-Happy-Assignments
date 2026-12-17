# Bài tập mẫu Lab 6 (Học tăng cường với MDP và Q-Learning)

## 1. MDP (Markov Decision Process)

MDP mô tả bài toán ra quyết định tuần tự trong môi trường có yếu tố ngẫu nhiên thông qua 5 thành phần: tập trạng thái `S`, tập hành động `A`, xác suất chuyển trạng thái `P(s' | s, a)`, hàm thưởng tức thời `R(s, a)` và hệ số chiết khấu `gamma` trong khoảng `[0, 1)`. Khi đã biết đầy đủ mô hình môi trường (`P` và `R`), ta có thể tìm hàm giá trị tối ưu `V*(s)` và chính sách tối ưu `pi*(s)` bằng quy hoạch động (Value Iteration hoặc Policy Iteration).

### Bài tập mẫu 1: Quản lý hàng tồn kho hàng ngày với Value Iteration

Mô phỏng cửa hàng có tồn kho từ `0` đến `4` đơn vị, mỗi ngày đặt thêm từ `0` đến `3` đơn vị (giá nhập `1.0`, phí lưu kho `0.5`, giá bán `2.0`), nhu cầu mua ngẫu nhiên từ `0` đến `4` với phân phối `[0.1, 0.2, 0.4, 0.2, 0.1]` và `gamma = 0.9`.

Code làm: [Bài tập mẫu 1](./BaiTapMau1.py)

Kết quả:

```text
Value Iteration hội tụ sau 72 vòng lặp:

Giá trị tối ưu của từng trạng thái:
  Trạng thái 0: V*(0) = 13.80
  Trạng thái 1: V*(1) = 14.30
  Trạng thái 2: V*(2) = 14.80
  Trạng thái 3: V*(3) = 15.21
  Trạng thái 4: V*(4) = 15.25

Chính sách đặt hàng tối ưu:
  Ở trạng thái 0, đặt hàng 2 đơn vị.
  Ở trạng thái 1, đặt hàng 1 đơn vị.
  Ở trạng thái 2, đặt hàng 0 đơn vị.
  Ở trạng thái 3, đặt hàng 0 đơn vị.
  Ở trạng thái 4, đặt hàng 0 đơn vị.
```

Nhận xét: Thuật toán hình thành quy tắc bù hàng về ngưỡng 2 đơn vị (`s + a = 2` khi tồn kho thấp và ngừng đặt khi tồn từ 2 trở lên). Mức 2 đơn vị khớp với đỉnh nhu cầu phổ biến nhất của thị trường (40% ở mức 2 đơn vị), giúp đủ hàng bán mà không bị đội chi phí lưu kho.

## 2. Phương pháp Q-Learning

Q-Learning là thuật toán học tăng cường không cần biết trước mô hình chuyển trạng thái (model-free). Tác nhân trực tiếp tương tác với môi trường theo chiến lược `epsilon-greedy` và cập nhật dần bảng giá trị hành động `Q(s, a)` dựa trên sai số TD sau mỗi bước đi.

### Bài tập mẫu 2: Tìm đường đi ngắn nhất trên lưới 5x5 với Q-Learning

Tác nhân xuất phát từ ô `(0, 0)` tìm đường đến đích `(4, 4)` trên lưới trống `5x5` với 4 hướng di chuyển (`alpha = 0.1`, `gamma = 0.9`, `epsilon = 0.2`, thưởng `+10` khi tới đích và `-1` cho mỗi bước thường).

Code làm: [Bài tập mẫu 2](./BaiTapMau2.py)

Kết quả:

```text
Số bước đi từ (0, 0) đến (4, 4): 8 bước | Tổng phần thưởng: 3.0
Đường đi tối ưu tìm được từ Q-Learning: [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (4, 3), (4, 4)]

Lưới chính sách mũi tên 5x5:
  →  ↓  ↓  ↓  ↓
  →  ↓  ↓  ↓  ↓
  →  ↓  ↓  →  ↓
  →  →  ↓  →  ↓
  →  →  →  →  G
```

Nhận xét: Sau 1.000 tập huấn luyện, tác nhân tìm được lộ trình dài đúng 8 bước (bằng khoảng cách Manhattan tối thiểu `4 + 4 = 8` trên lưới `5x5`), nhận tổng thưởng `-1 * 7 + 10 = 3.0`.

# Bài tập tại lớp

## Bài 1. Tối ưu lộ trình cho xe giao hàng (MDP và Value Iteration)

Yêu cầu: Mô hình hóa bài toán xe giao hàng đi qua chuỗi địa điểm có xác suất tắc đường dưới dạng MDP, giải bằng Value Iteration và viết mã mô phỏng lộ trình di chuyển của xe.

Bài làm:
- Ta xây dựng tuyến giao hàng gồm 5 trạm từ `A (0)` đến `E (4, đích)`. Ở mỗi trạm xe chọn `Đường chính` (ổn định, xác suất thông thoáng 85% đến 90%, chi phí `-2.0` đến `-2.5`) hoặc `Đường tắt` (nếu thoáng chỉ mất `-1.0`, nhưng ở các chặng nội đô `A -> B -> C -> D` xác suất tắc đường từ 50% đến 60% với mức phạt kẹt lại trạm cũ `-7.0` đến `-8.0`; riêng chặng ngoại ô cuối `D -> E` đường tắt thông thoáng 85%).
- Sau khi tìm `V*(s)` và `pi*(s)`, ta mô phỏng hành trình thực tế và chạy 500 chuyến để so sánh với chiến lược luôn rẽ đường tắt.
- Code làm: [Bài 1](./Bai1.py)

Kết quả:

```text
BÀI 1: TỐI ƯU LỘ TRÌNH XE GIAO HÀNG (VALUE ITERATION)
Giá trị kỳ vọng V*(s) và chính sách chọn tuyến tại từng trạm:
  Trạm A: V* =  -8.21 | Chọn tuyến -> Đường chính
  Trạm B: V* =  -6.39 | Chọn tuyến -> Đường chính
  Trạm C: V* =  -4.02 | Chọn tuyến -> Đường chính
  Trạm D: V* =  -1.68 | Chọn tuyến -> Đường tắt
  Trạm E (Đích): V* = 0.00

Đánh giá qua 500 chuyến mô phỏng:
  Chính sách tối ưu MDP:      Phần thưởng TB = -9.78 (ít hao phí hơn)
  Luôn đi đường tắt mạo hiểm: Phần thưởng TB = -32.32
```

Nhận xét: Value Iteration tự động phân biệt điều kiện giao thông từng chặng: ở 3 trạm nội đô `A, B, C` xe giữ lộ trình `Đường chính` để tránh rủi ro kẹt cứng, nhưng khi ra tới trạm ngoại ô `D` thì chuyển sang `Đường tắt` để tiết kiệm thời gian. Qua 500 chuyến mô phỏng, chính sách MDP giảm hơn 3 lần chi phí hao phí trung bình so với việc luôn chọn đường tắt (`-9.78` so với `-32.32`).

## Bài 2. Quản lý hàng tồn kho hàng tuần (MDP và Value Iteration)

Yêu cầu: Mô hình hóa bài toán đặt hàng hàng tuần có giới hạn sức chứa kho bằng MDP, tìm chính sách đặt hàng tối ưu và mô phỏng vận hành kho hàng.

Bài làm:
- Kho có sức chứa tối đa `4` đơn vị (`s + a <= 4`), giá nhập `1.5`, phí lưu kho đầu tuần `0.5`, giá bán `3.0`, nhu cầu tuần từ `0` đến `3` với xác suất `[0.1, 0.3, 0.4, 0.2]` và `gamma = 0.9`. Ta giải bằng Value Iteration rồi chạy mô phỏng 12 tuần liên tiếp.
- Code làm: [Bài 2](./Bai2.py)

Kết quả:

```text
BÀI 2: QUẢN LÝ HÀNG TỒN KHO HÀNG TUẦN (VALUE ITERATION)
Bảng giá trị tối ưu và chính sách đặt hàng:
  Tồn kho đầu tuần 0 đơn vị -> V*(0) =  19.50 | Đặt thêm: 2 đơn vị
  Tồn kho đầu tuần 1 đơn vị -> V*(1) =  20.50 | Đặt thêm: 1 đơn vị
  Tồn kho đầu tuần 2 đơn vị -> V*(2) =  21.50 | Đặt thêm: 0 đơn vị
  Tồn kho đầu tuần 3 đơn vị -> V*(3) =  22.30 | Đặt thêm: 0 đơn vị
  Tồn kho đầu tuần 4 đơn vị -> V*(4) =  22.58 | Đặt thêm: 0 đơn vị

Tổng lợi nhuận 12 tuần: 28.00 (Trung bình 2.33/tuần)
```

Nhận xét: Khi giá nhập là `1.5` và giá bán `3.0`, việc đặt dư lên 3 hoặc 4 đơn vị dễ làm tồn đọng hàng qua tuần sau và tốn thêm phí lưu kho `0.5`/đơn vị, nên chính sách tối ưu duy trì lượng hàng sẵn có ở mức 2 đơn vị mỗi đầu tuần. Trong 12 tuần mô phỏng, cửa hàng thu về tổng lợi nhuận `28.00` và chỉ bị lỗ nhẹ duy nhất ở tuần thứ 5 khi nhu cầu rơi vào mức 0.

## Bài 3. Tối ưu hóa chiến lược quảng cáo hàng ngày (Q-Learning)

Yêu cầu: Xây dựng mô hình Q-Learning với trạng thái là lượng khách hiện tại (`Ít khách`, `Khách trung bình`, `Đông khách`) và hành động là mức chi quảng cáo (`Thấp`, `Trung bình`, `Cao`), tìm chính sách tối ưu và mô phỏng.

Bài làm:
- Chi phí 3 gói quảng cáo lần lượt là `[1.0, 2.5, 5.5]`, doanh thu ứng với 3 mức khách đạt được là `[2.0, 6.0, 10.0]`. Ta huấn luyện Q-Learning trong 3.000 tập (mỗi tập 30 ngày, `alpha = 0.1`, `gamma = 0.85`, giảm dần `epsilon` từ `1.0` về `0.05`).
- Code làm: [Bài 3](./Bai3.py)

Kết quả:

```text
Bảng Q-Table sau khi huấn luyện:
                  QC Thấp  QC Trung bình  QC Cao
Ít khách            23.85          25.08   26.28
Khách trung bình    25.90          27.76   25.32
Đông khách          28.13          31.00   27.59

Chính sách quảng cáo tối ưu theo từng trạng thái khách hàng:
  Khi [Ít khách        ] -> Chọn [QC Cao       ] (Q = 26.28)
  Khi [Khách trung bình] -> Chọn [QC Trung bình] (Q = 27.76)
  Khi [Đông khách      ] -> Chọn [QC Trung bình] (Q = 31.00)

Mô phỏng 30 ngày từ trạng thái Ít khách: Tổng lợi nhuận = 163.00 (TB 5.43/ngày)
```

Nhận xét: Bảng Q phản ánh hợp lý bài toán chi phí và doanh thu: khi đang vắng khách, công ty cần chấp nhận chi gói `QC Cao` (`5.5`) để đẩy lượng khách bật lên nhóm cao; nhưng khi đã có tệp khách trung bình hoặc đông khách, chuyển về `QC Trung bình` (`2.5`) giúp giữ nhịp khách ổn định mà tiết kiệm được `3.0` chi phí mỗi ngày, mang lại lợi nhuận dài hạn cao hơn.

## Bài 4. Thực hiện lại Bài 1 và Bài 2 với Q-Learning

Yêu cầu: Giải lại bài toán lộ trình giao hàng (Bài 1) và quản lý tồn kho tuần (Bài 2) bằng Q-Learning (không dùng xác suất chuyển trạng thái biết trước), sau đó đối chiếu với nghiệm chuẩn MDP.

### Bài 4.1: Tối ưu lộ trình xe giao hàng với Q-Learning

Code làm: [Bài 4.1](./Bai4_1.py)

Kết quả:

```text
Bảng Q-table học được tại 4 trạm xuất phát/trung gian:
        Đường chính  Đường tắt
Trạm A        -7.64     -11.05
Trạm B        -5.98      -9.87
Trạm C        -3.63      -6.64
Trạm D        -2.90      -1.42

Đối chiếu Q-Learning với nghiệm chuẩn Value Iteration (Bài 1):
Tram  V_MDP  max_Q ChinhSach_MDP ChinhSach_QLearning
   A  -8.21  -7.64   Đường chính         Đường chính
   B  -6.39  -5.98   Đường chính         Đường chính
   C  -4.02  -3.63   Đường chính         Đường chính
   D  -1.68  -1.42     Đường tắt           Đường tắt
```

### Bài 4.2: Quản lý tồn kho hàng tuần với Q-Learning

Code làm: [Bài 4.2](./Bai4_2.py)

Kết quả:

```text
Đối chiếu kết quả giữa Value Iteration (Bài 2) và Q-Learning:
 TonKho  V_MDP  max_Q  DatHang_MDP  DatHang_QLearning
      0  19.50  19.88            2                  2
      1  20.50  21.07            1                  1
      2  21.50  21.68            0                  0
      3  22.30  21.92            0                  0
      4  22.58  22.72            0                  0
```

Nhận xét: Dù không được cung cấp trước ma trận xác suất tắc đường hay phân phối nhu cầu tuần, Q-Learning sau khi trải nghiệm đủ số tập đã tìm lại chính sách trùng khớp 100% với nghiệm quy hoạch động Value Iteration ở cả hai bài toán (4/4 trạm giao hàng và 5/5 mức tồn kho), đồng thời giá trị `max_a Q(s, a)` hội tụ rất sát `V*(s)`.
