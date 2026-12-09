# Bài 2. Đổi ngưỡng dự đoán xác suất (ví dụ 0.6, 0.7,… thay vì 0.5) và quan sát sự thay đổi trong kết quả dự đoán.
# Mục tiêu:
# 1. Huấn luyện mô hình Hồi quy Logistic (Logistic Regression) dự đoán khả năng mắc bệnh theo chỉ số BMI.
# 2. Thay đổi ngưỡng phân loại xác suất (Decision Threshold) từ 0.2 đến 0.8 (thay vì ngưỡng mặc định 0.5).
# 3. Tính toán và so sánh ma trận nhầm lẫn (Confusion Matrix), Accuracy, Precision, Recall, Specificity, F1-score ở từng ngưỡng.
# 4. Trực quan hóa sự đánh đổi (Trade-off) giữa Precision và Recall, đường cong ROC-AUC, và phân tích ý nghĩa thực tế trong y tế.

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)

def TaoDuLieuBMIVaHuanLuyen():
    """
    Sinh dữ liệu mô phỏng mối liên hệ giữa BMI và khả năng mắc bệnh,
    sau đó huấn luyện mô hình Logistic Regression.
    """
    np.random.seed(42)
    n_samples = 300
    # Chỉ số BMI từ 15 đến 38
    BMI = np.random.uniform(15, 38, n_samples)

    # Xác suất mắc bệnh tăng phi tuyến tính theo chỉ số BMI qua hàm sigmoid
    # Điểm chuyển giao quanh mốc BMI = 25 (ngưỡng thừa cân theo WHO)
    prob = 1 / (1 + np.exp(-(0.45 * (BMI - 25.0))))
    y = np.random.binomial(1, prob)

    X = BMI.reshape(-1, 1)

    # Chia dữ liệu 75% Train và 25% Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Huấn luyện mô hình Logistic Regression
    model = LogisticRegression()
    model.fit(X_train, y_train)

    return model, X, y, X_test, y_test

def KhaoSatCacNguongXacSuat(model, X_test, y_test):
    """
    Khảo sát kết quả dự đoán với các ngưỡng xác suất khác nhau: 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8
    """
    print("\n" + "="*70)
    print("--- KHẢO SÁT ẢNH HƯỞNG CỦA VIỆC ĐỔI NGƯỠNG DỰ ĐOÁN XÁC SUẤT ---")
    print("="*70)

    # Lấy xác suất dự đoán mắc bệnh (nhãn 1)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Danh sách các ngưỡng khảo sát theo yêu cầu đề bài
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    summary_list = []

    print(f"\nTổng số mẫu kiểm tra: {len(y_test)} (Khỏe mạnh [0]: {sum(y_test==0)}, Mắc bệnh [1]: {sum(y_test==1)})")
    print("-" * 70)

    for thresh in thresholds:
        # Phân loại dựa trên ngưỡng tùy chỉnh: nếu xác suất >= threshold thì gán nhãn 1, ngược lại 0
        y_pred_thresh = (y_prob >= thresh).astype(int)

        # Tính toán ma trận nhầm lẫn
        cm = confusion_matrix(y_test, y_pred_thresh)
        tn, fp, fn, tp = cm.ravel()

        # Tính toán các chỉ số đánh giá cốt lõi
        acc = accuracy_score(y_test, y_pred_thresh)
        prec = precision_score(y_test, y_pred_thresh, zero_division=0)
        rec = recall_score(y_test, y_pred_thresh, zero_division=0)
        f1 = f1_score(y_test, y_pred_thresh, zero_division=0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        summary_list.append({
            'Ngưỡng (Threshold)': thresh,
            'TP (Đoán trúng bệnh)': tp,
            'FP (Báo nhầm)': fp,
            'TN (Đoán trúng khỏe)': tn,
            'FN (Bỏ sót bệnh)': fn,
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall (Độ nhạy)': round(rec, 4),
            'Specificity': round(specificity, 4),
            'F1-Score': round(f1, 4)
        })

        # In chi tiết ở các ngưỡng tiêu biểu
        if thresh in [0.3, 0.5, 0.7]:
            print(f"\n>>> Chi tiết tại Ngưỡng Threshold = {thresh}:")
            print(f"    - Ma trận nhầm lẫn:\n      [[TN={tn}, FP={fp}]\n       [FN={fn}, TP={tp}]]")
            print(f"    - Accuracy: {acc*100:.2f}% | Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1:.4f}")

    df_summary = pd.DataFrame(summary_list)
    print("\n" + "="*70)
    print("BẢNG TỔNG HỢP SO SÁNH CÁC CHỈ SỐ KHI THAY ĐỔI NGƯỠNG DỰ ĐOÁN:")
    print("="*70)
    print(df_summary.to_string(index=False))

    return df_summary, y_prob

def TrucQuanHoaKetQua(df_summary, model, X_test, y_test, y_prob):
    """
    Vẽ biểu đồ phân tích đa chiều về tác động của việc đổi ngưỡng
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Đồ thị 1: Trade-off giữa Precision, Recall, Accuracy và F1-Score
    axes[0].plot(df_summary['Ngưỡng (Threshold)'], df_summary['Accuracy'], marker='o', label='Accuracy (Độ chính xác)', linewidth=2)
    axes[0].plot(df_summary['Ngưỡng (Threshold)'], df_summary['Precision'], marker='s', label='Precision (Độ chuẩn xác)', linewidth=2)
    axes[0].plot(df_summary['Ngưỡng (Threshold)'], df_summary['Recall (Độ nhạy)'], marker='^', label='Recall (Độ nhạy)', linewidth=2)
    axes[0].plot(df_summary['Ngưỡng (Threshold)'], df_summary['F1-Score'], marker='d', label='F1-Score', linewidth=2, linestyle='--')
    axes[0].axvline(0.5, color='gray', linestyle=':', label='Ngưỡng mặc định 0.5')
    axes[0].set_title('Sự đánh đổi (Trade-off) theo Ngưỡng Threshold', fontsize=12)
    axes[0].set_xlabel('Ngưỡng dự đoán (Threshold)', fontsize=11)
    axes[0].set_ylabel('Giá trị chỉ số (0 - 1)', fontsize=11)
    axes[0].set_ylim(0.4, 1.05)
    axes[0].legend(loc='lower left', fontsize=9)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Đồ thị 2: Đường cong ROC và vị trí các ngưỡng
    fpr, tpr, roc_thresh = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    axes[1].plot(fpr, tpr, color='darkorange', linewidth=2, label=f'Đường cong ROC (AUC = {auc_score:.4f})')
    axes[1].plot([0, 1], [0, 1], color='navy', linestyle='--', label='Dự đoán ngẫu nhiên')

    # Đánh dấu các mốc ngưỡng 0.3, 0.5, 0.7 lên ROC curve
    for t_mark, color_mark in zip([0.3, 0.5, 0.7], ['green', 'blue', 'red']):
        idx = np.argmin(np.abs(roc_thresh - t_mark))
        axes[1].scatter(fpr[idx], tpr[idx], color=color_mark, s=80, zorder=5, label=f'Threshold = {t_mark}')

    axes[1].set_title('Đường cong ROC (Receiver Operating Characteristic)', fontsize=12)
    axes[1].set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    axes[1].set_ylabel('True Positive Rate (Recall)', fontsize=11)
    axes[1].legend(loc='lower right', fontsize=9)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    # Đồ thị 3: Đường cong Sigmoid và dịch chuyển điểm cắt BMI tương ứng với các ngưỡng
    X_curve = np.linspace(15, 38, 300).reshape(-1, 1)
    y_curve_prob = model.predict_proba(X_curve)[:, 1]

    axes[2].plot(X_curve, y_curve_prob, color='purple', linewidth=2, label='Đường hồi quy Logistic (Xác suất)')
    axes[2].scatter(X_test, y_test, c=y_test, cmap='bwr', alpha=0.6, edgecolors='k', label='Dữ liệu Test')
    axes[2].axhline(0.5, color='blue', linestyle='--', label='Ngưỡng 0.5 (BMI cắt chuẩn)')
    axes[2].axhline(0.7, color='red', linestyle='--', label='Ngưỡng 0.7 (Khắt khe hơn)')
    axes[2].axhline(0.3, color='green', linestyle='--', label='Ngưỡng 0.3 (Nhạy hơn)')
    axes[2].set_title('Dịch chuyển Ranh giới quyết định trên đường Sigmoid', fontsize=12)
    axes[2].set_xlabel('Chỉ số BMI', fontsize=11)
    axes[2].set_ylabel('Xác suất mắc bệnh', fontsize=11)
    axes[2].legend(loc='upper left', fontsize=8)
    axes[2].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

def NhanXetVaKetLuan():
    """
    Tổng kết và đưa ra giải thích lý thuyết, ý nghĩa thực tế của việc thay đổi ngưỡng.
    """
    print("\n" + "="*70)
    print(">>> NHẬN XÉT VÀ BÌNH LUẬN VỀ THAY ĐỔI NGƯỠNG DỰ ĐOÁN XÁC SUẤT:")
    print("="*70)
    print("""
1. Khi TĂNG ngưỡng dự đoán (Threshold = 0.6, 0.7, 0.8 thay vì 0.5):
   - Mô hình trở nên "khắt khe" và thận trọng hơn trước khi kết luận bệnh nhân có bệnh.
   - Số ca dự đoán dương tính (Dự đoán mắc bệnh) GIẢM đi.
   - Số ca báo động giả (False Positives - FP) GIẢM -> Precision TĂNG cao (người nào được kết luận mắc bệnh thì độ tin cậy rất cao).
   - Tuy nhiên, số ca bỏ sót bệnh nhân (False Negatives - FN) TĂNG lên -> Recall GIẢM mạnh.
   - Hệ quả thực tế: Người bệnh thực sự có thể bị chẩn đoán nhầm là bình thường và mất cơ hội điều trị kịp thời.

2. Khi GIẢM ngưỡng dự đoán (Threshold = 0.4, 0.3, 0.2 thay vì 0.5):
   - Mô hình trở nên "nhạy bén" hơn, dễ dàng kết luận nguy cơ mắc bệnh hơn.
   - Số ca bỏ sót bệnh (False Negatives - FN) GIẢM tối đa -> Recall TĂNG vọt (tiệm cận 100%).
   - Tuy nhiên, số ca báo động nhầm (False Positives - FP) TĂNG lên -> Precision GIẢM.
   - Hệ quả thực tế: Nhiều người khỏe mạnh phải đi xét nghiệm chuyên sâu, làm tăng chi phí và gây lo lắng tâm lý.

3. Ứng dụng thực tiễn trong ngành Y tế và Khoa học Dữ liệu:
   - Trong chẩn đoán y khoa nguy hiểm (ung thư, đột quỵ, bệnh truyền nhiễm hiểm nghèo): Người ta thường CHẤP NHẬN HẠ NGƯỠNG (ví dụ 0.3 hoặc 0.4) để tối đa hóa RECALL, tuyệt đối không được bỏ sót bệnh nhân ("thà xét nghiệm nhầm còn hơn bỏ sót").
   - Trong các bài toán lọc thư rác (Spam Filter) hoặc cấp khoản vay tín dụng rủi ro cao: Thường TĂNG NGƯỠNG (ví dụ 0.7 - 0.8) để tối đa hóa PRECISION, tránh xóa nhầm thư quan trọng của người dùng.
    """)

if __name__ == "__main__":
    model, X, y, X_test, y_test = TaoDuLieuBMIVaHuanLuyen()
    df_summary, y_prob = KhaoSatCacNguongXacSuat(model, X_test, y_test)
    TrucQuanHoaKetQua(df_summary, model, X_test, y_test, y_prob)
    NhanXetVaKetLuan()
