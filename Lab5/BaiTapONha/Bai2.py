# Bài 2. Thuật toán LDA để phân loại đa lớp với Logistic Regression trên tập Digits
# Yêu cầu:
# 1. Tải tập dữ liệu Digits từ sklearn.datasets.
# 2. Áp dụng LDA để giảm chiều dữ liệu xuống còn 9 thành phần.
# 3. Huấn luyện mô hình Logistic Regression trên dữ liệu đã giảm chiều và kiểm tra độ chính xác.
# 4. So sánh độ chính xác giữa dữ liệu gốc (trước giảm chiều) và dữ liệu sau khi giảm chiều bằng LDA.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Tải dữ liệu Digits (1797 mẫu, 64 đặc trưng, 10 lớp -> tối đa 10 - 1 = 9 chiều LDA)
digits = load_digits()
X = digits.data
y = digits.target
class_labels = [str(i) for i in range(10)]

print(f"Bộ dữ liệu Digits: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng, {len(class_labels)} lớp (0-9)")

# 2. Chia dữ liệu 70% train / 30% test trước khi fit bộ chuẩn hóa và LDA để tránh rò rỉ nhãn tập test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Mô hình 1: Logistic Regression trên dữ liệu gốc 64 chiều đã chuẩn hóa
clf_orig = LogisticRegression(max_iter=1000, random_state=42)
clf_orig.fit(X_train_scaled, y_train)
y_pred_orig = clf_orig.predict(X_test_scaled)

acc_orig = accuracy_score(y_test, y_pred_orig)
f1_orig = f1_score(y_test, y_pred_orig, average="macro")
cm_orig = confusion_matrix(y_test, y_pred_orig)

# 4. Mô hình 2: Giảm chiều bằng LDA xuống 9 thành phần (fit trên tập train) rồi chạy Logistic Regression
lda = LDA(n_components=9)
X_train_lda = lda.fit_transform(X_train_scaled, y_train)
X_test_lda = lda.transform(X_test_scaled)

evr = lda.explained_variance_ratio_
print("\nTỷ lệ phương sai phân biệt của 9 thành phần LDA (trên tập train):")
for idx, ratio in enumerate(evr, start=1):
    print(f"  LD{idx}: {ratio * 100:.2f}%")
print(f"Tổng phương sai phân biệt giữ lại: {evr.sum() * 100:.2f}%")

clf_lda = LogisticRegression(max_iter=1000, random_state=42)
clf_lda.fit(X_train_lda, y_train)
y_pred_lda = clf_lda.predict(X_test_lda)

acc_lda = accuracy_score(y_test, y_pred_lda)
f1_lda = f1_score(y_test, y_pred_lda, average="macro")
cm_lda = confusion_matrix(y_test, y_pred_lda)

# 5. Bảng tổng hợp so sánh trước và sau giảm chiều bằng LDA
df_compare = pd.DataFrame(
    [
        {
            "MoHinh": "Logistic Regression (Dữ liệu gốc)",
            "SoChieu": X_train_scaled.shape[1],
            "Accuracy (%)": round(acc_orig * 100, 2),
            "Macro_F1": round(f1_orig, 4),
            "SoMauSai": int((y_test != y_pred_orig).sum()),
        },
        {
            "MoHinh": "Logistic Regression (Sau LDA 9 chiều)",
            "SoChieu": X_train_lda.shape[1],
            "Accuracy (%)": round(acc_lda * 100, 2),
            "Macro_F1": round(f1_lda, 4),
            "SoMauSai": int((y_test != y_pred_lda).sum()),
        },
    ]
)

print(f"\nKết quả so sánh trên tập kiểm tra ({len(y_test)} mẫu):")
print(df_compare.to_string(index=False))

print("\nMa trận nhầm lẫn sau khi giảm chiều bằng LDA (9 chiều):")
print(cm_lda)
print("\nBáo cáo phân loại chi tiết (LDA 9 chiều + Logistic Regression):")
print(classification_report(y_test, y_pred_lda, target_names=class_labels))

# 6. Trực quan hóa: Hình chiếu LD1-LD2 và so sánh 2 ma trận nhầm lẫn
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

sc_plot = axes[0].scatter(X_test_lda[:, 0], X_test_lda[:, 1], c=y_test, cmap="tab10", s=22, alpha=0.8)
axes[0].set_title("Tập kiểm tra chiếu trên 2 trục đầu LD1 - LD2")
axes[0].set_xlabel(f"LD1 ({evr[0] * 100:.2f}%)")
axes[0].set_ylabel(f"LD2 ({evr[1] * 100:.2f}%)")
fig.colorbar(sc_plot, ax=axes[0], ticks=range(10), label="Chữ số")
axes[0].grid(True, linestyle="--", alpha=0.35)

sns.heatmap(
    cm_orig,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels,
    cbar=False,
    ax=axes[1],
)
axes[1].set_title(f"Dữ liệu gốc 64 chiều (Acc: {acc_orig * 100:.2f}%)")
axes[1].set_xlabel("Dự đoán")
axes[1].set_ylabel("Thực tế")

sns.heatmap(
    cm_lda,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    xticklabels=class_labels,
    yticklabels=class_labels,
    cbar=False,
    ax=axes[2],
)
axes[2].set_title(f"Sau LDA 9 chiều (Acc: {acc_lda * 100:.2f}%)")
axes[2].set_xlabel("Dự đoán")
axes[2].set_ylabel("Thực tế")

plt.tight_layout()
plt.show()
