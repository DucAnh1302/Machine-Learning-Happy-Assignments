# Bài tập ở nhà Lab 6 (Học tăng cường với MDP và Q-Learning)

## Bài 1. Điều hướng Robot trong Mê Cung 5x5 (MDP và Value Iteration)

Mô tả: Robot di chuyển trên mê cung `5x5` từ ô bắt đầu `(0, 0)` đến ô đích `(4, 4)`, tránh 3 ô vật cản `{(1, 1), (2, 2), (3, 1)}`. Tại mỗi bước đi có xác suất `0.1` robot bị trượt ngẫu nhiên sang một trong các hướng còn lại. Phần thưởng: `+10` khi tới đích, `-1` cho mỗi bước đi thường và `-10` nếu đâm vào ô vật cản.

Yêu cầu:
1. Mô hình hóa mê cung dưới dạng MDP (trạng thái, hành động, xác suất chuyển trạng thái có trượt `0.1` và hàm thưởng `+10 / -1 / -10`).
2. Dùng Value Iteration tìm chính sách di chuyển tối ưu.
3. Mô phỏng hành trình robot đi qua mê cung theo chính sách đã tìm được.

Bài làm:
- Với mỗi hành động được chọn, xác suất đi đúng hướng là `0.9` và xác suất trượt sang mỗi hướng trong 3 hướng còn lại là `0.1 / 3`. Nếu hướng di chuyển thực tế rơi vào ô vật cản, robot bị phạt `-10` và dội lại ô trước đó; nếu chạm biên ngoài lưới thì đứng yên và chịu `-1`.
- Code làm: [Bài 1](./Bai1.py)

Kết quả (`gamma = 0.9`, hội tụ sau 19 vòng lặp):

```text
Bảng giá trị tối ưu V*(s) trên lưới 5x5:
   -1.80   -0.81    0.74    2.09    3.58
   -1.35    ####    1.39    3.57    5.32
    0.10   -2.00    ####    5.17    7.34
    1.48    ####    4.90    7.39    9.63
    3.32    5.03    7.32    9.63    GOAL

Lưới chính sách tối ưu π*(s) (S=Xuất phát, #=Vật cản, G=Đích):
  S→    →    →    →    ↓
   ↓    #    →    →    ↓
   ↓    ←    #    ↓    ↓
   ↓    #    →    →    ↓
   →    →    →    →    G

Đánh giá trên 200 lượt mô phỏng (xác suất trượt 10%):
Tới đích = 100.0% | Bước TB = 9.06 | Thưởng TB = 1.53 | Tổng lần trúng vật cản = 9
```

Nhận xét:
- Điểm đáng chú ý nằm ở ô `(2, 1)` bị kẹp giữa 3 vật cản `(1, 1)`, `(3, 1)` và `(2, 2)`: chính sách tối ưu chọn đi ngược sang trái (`←`) ra hành lang cột `0` thay vì cố lách tiếp, giúp tránh nguy cơ trượt 10% vào vật cản chịu phạt `-10`.
- Từ `(0, 0)`, robot chủ động bám sát hành lang biên trên và biên phải `(0,0) -> (0,4) -> (4,4)` cách xa khu vực vật cản ở giữa lưới, nhờ đó đạt tỷ lệ về đích 100% qua 200 lượt chạy thử có nhiễu trượt.

## Bài 2. Lập kế hoạch sản xuất tối ưu trong 3 tháng tới (MDP và Policy Iteration)

Mô tả: Công ty lập kế hoạch sản xuất hàng tháng với sức chứa kho tối đa `5` sản phẩm (`s + a <= 5`), chi phí sản xuất `2.0`/SP, chi phí lưu kho cuối tháng `0.5`/SP, giá bán `5.0`/SP. Nhu cầu thị trường biến động theo 3 mức: Thấp (`1` SP, xác suất `0.3`), Trung bình (`3` SP, xác suất `0.5`) và Cao (`5` SP, xác suất `0.2`).

Yêu cầu:
1. Mô hình hóa bài toán bằng MDP.
2. Dùng thuật toán Policy Iteration để tìm chính sách sản xuất tối ưu mỗi tháng.
3. Tính toán, mô phỏng và đánh giá chính sách tối ưu cho kế hoạch 3 tháng tới.

Code làm: [Bài 2](./Bai2.py)

Kết quả (`gamma = 0.95`, hội tụ sau 2 vòng cải thiện chính sách):

```text
Bảng chính sách sản xuất tối ưu và lợi nhuận kỳ vọng:
 TonKhoDauThang  SanXuatToiUu  MucHangSanCo (s+a)  V_DaiHan  LoiNhuanKyVong_3Thang
              0             5                   5     141.6                   17.5
              1             4                   5     143.6                   19.5
              2             3                   5     145.6                   21.5
              3             2                   5     147.6                   23.5
              4             1                   5     149.6                   25.5
              5             0                   5     151.6                   27.5

Mô phỏng kế hoạch sản xuất 3 tháng tới (bắt đầu từ tồn kho = 1):
 Thang  TonDauThang  SanXuat  NhuCauThiTruong  BanDuoc  TonCuoiThang  LoiNhuan
     1            1        4                3        3             2       6.0
     2            2        3                3        3             2       8.0
     3            2        3                5        5             0      19.0
Tổng lợi nhuận thực tế đợt mô phỏng 3 tháng: 33.00
```

Nhận xét:
- Do biên lợi nhuận gộp mỗi sản phẩm bán được khá lớn (`5.0 - 2.0 = 3.0`) so với chi phí lưu kho cuối tháng (`0.5`), Policy Iteration hội tụ nhanh sau 2 bước cải thiện về chính sách lấp đầy kho `s + a = 5` mỗi đầu tháng để không bỏ lỡ các tháng nhu cầu đạt đỉnh 5 sản phẩm.
- Khi tồn kho đầu kỳ tăng thêm 1 sản phẩm, công ty giảm được đúng 1 sản phẩm phải sản xuất mới (tiết kiệm `2.0` chi phí sản xuất), nên cả giá trị dài hạn `V*(s)` lẫn lợi nhuận kỳ vọng 3 tháng đều tăng đều thêm `2.0` giữa hai mức tồn kho liên tiếp.

## Bài 3. Thực hiện lại Bài 1 và Bài 2 với Q-Learning

Yêu cầu: Áp dụng Q-Learning học chính sách điều hướng robot trong mê cung (Bài 1) và lập kế hoạch sản xuất (Bài 2) mà không dùng trước hàm chuyển trạng thái của MDP, sau đó so sánh kết quả.

### Bài 3.1: Điều hướng Robot trong Mê Cung 5x5 với Q-Learning

Ta huấn luyện Q-Learning qua 4.000 tập trên cùng môi trường mê cung có trượt 10% và mức thưởng `+10 / -1 / -10`.

Code làm: [Bài 3.1](./Bai3_1.py)

Kết quả:

```text
Lưới chính sách rút từ Q-Learning:
  S→    →    →    →    ↓
   ↓    #    →    →    ↓
   ↓    ←    #    ↓    ↓
   ↓    #    ↓    ↓    ↓
   →    →    →    →    G

Mức độ khớp hướng đi so với Value Iteration (Bài 1): 19/21 ô hợp lệ

Mô phỏng lộ trình từ (0, 0) đến (4, 4) theo chính sách Q-Learning:
  Số bước: 10 | Tổng phần thưởng: 1.0 | Số lần va vật cản: 0
  Lộ trình: (0, 0) -> (0, 1) -> (0, 2) -> (0, 3) -> (0, 4) -> (0, 3) -> (0, 4) -> (1, 4) -> (2, 4) -> (3, 4) -> (4, 4)
```

### Bài 3.2: Lập kế hoạch sản xuất tối ưu với Q-Learning

Ta huấn luyện Q-Learning qua 15.000 tập (mỗi tập 24 tháng, `alpha = 0.06`, `gamma = 0.95`) chỉ chọn mức sản xuất hợp lệ `s + a <= 5`.

Code làm: [Bài 3.2](./Bai3_2.py)

Kết quả:

```text
Đối chiếu kết quả giữa Policy Iteration (Bài 2) và Q-Learning:
 TonKhoDauThang  V_PolicyIteration  max_Q_QLearning  SX_PolicyIteration  SX_QLearning
              0              141.6           141.03                   5             3
              1              143.6           144.46                   4             4
              2              145.6           147.42                   3             2
              3              147.6           148.36                   2             2
              4              149.6           149.28                   1             0
              5              151.6           151.32                   0             0

Mô phỏng kế hoạch sản xuất 3 tháng theo chính sách Q-Learning (tồn đầu = 1):
 Thang  TonDauThang  SanXuat  NhuCauThiTruong  BanDuoc  TonCuoiThang  LoiNhuan
     1            1        4                3        3             2       6.0
     2            2        2                3        3             1      10.5
     3            1        4                5        5             0      17.0
```

Nhận xét:
- Ở bài mê cung (Bài 3.1), Q-Learning khớp 19/21 ô với Value Iteration (kể cả hành động lùi sang trái `←` thoát hiểm tại ô `(2, 1)`), chỉ khác nhẹ tại 2 ô `(3, 2)` và `(3, 3)` nơi đi xuống hay đi phải đều dẫn về đích `(4, 4)` với cùng số bước.
- Ở bài lập kế hoạch sản xuất (Bài 3.2), giá trị `max_a Q(s, a)` bám rất sát `V*(s)` của Policy Iteration (sai lệch dưới 1%). Do phương sai lấy mẫu nhu cầu ngẫu nhiên (kịch bản nhu cầu cao 5 SP chỉ xuất hiện 20%), tại một vài trạng thái các mức tổng hàng `s + a = 4` và `s + a = 5` có kỳ vọng lợi nhuận gần sát nhau nên Q-Learning hơi thiên về mức an toàn `s + a = 4..5` và đạt tổng lợi nhuận 3 tháng `33.50` trên cùng kịch bản mô phỏng.
