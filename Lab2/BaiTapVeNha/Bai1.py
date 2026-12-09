# Bài 1. Thực nghiệm các giá trị khác nhau của kernel để đánh giá hiệu suất mô hình SVM
# Bộ dữ liệu: Breast Cancer (từ sklearn.datasets, tiếp nối từ BaiTapMau2.py)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import datasets
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Tải bộ dữ liệu Breast Cancer
cancer = datasets.load_breast_cancer()
X = cancer.data
y = cancer.target
target_names = ["Malignant", "Benign"]

print(f"Bộ dữ liệu Breast Cancer: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng")

# 2. Chia dữ liệu thành tập huấn luyện (80%) và tập kiểm tra (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Chuẩn hóa dữ liệu (fit trên tập train để tránh rò rỉ dữ liệu)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Thực nghiệm với 4 hàm kernel phổ biến của SVM
kernels = ["linear", "poly", "rbf", "sigmoid"]
ket_qua = []
conf_matrices = {}

for kernel in kernels:
    print("\n" + "=" * 60)
    print(f"Huấn luyện SVM với kernel = '{kernel}'")
    print("=" * 60)

    if kernel == "poly":
        svm_model = SVC(kernel=kernel, degree=3, C=1.0, gamma="scale", random_state=42)
    else:
        svm_model = SVC(kernel=kernel, C=1.0, gamma="scale", random_state=42)

    svm_model.fit(X_train_scaled, y_train)
    y_pred = svm_model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred)

    conf_matrices[kernel] = cm
    ket_qua.append(
        {
            "Kernel": kernel,
            "Accuracy": acc,
            "Accuracy (%)": round(acc * 100, 2),
            "Weighted F1": round(f1, 4),
            "Số mẫu đoán sai": int((y_test != y_pred).sum()),
        }
    )

    print(f"Độ chính xác (Accuracy): {acc:.4f} ({acc * 100:.2f}%)")
    print("Ma trận nhầm lẫn:")
    print(cm)
    print("Báo cáo phân loại:")
    print(classification_report(y_test, y_pred, target_names=target_names))

# 5. Tổng hợp kết quả so sánh
df_ket_qua = pd.DataFrame(ket_qua).sort_values(by="Accuracy", ascending=False)
print("\n" + "=" * 60)
print("BẢNG SO SÁNH HIỆU SUẤT CÁC KERNEL CỦA SVM (BREAST CANCER)")
print("=" * 60)
print(df_ket_qua[["Kernel", "Accuracy (%)", "Weighted F1", "Số mẫu đoán sai"]].to_string(index=False))

best_row = df_ket_qua.iloc[0]
print(
    f"\nKernel đạt kết quả tốt nhất: '{best_row['Kernel']}' "
    f"với Accuracy = {best_row['Accuracy (%)']:.2f}% (sai {best_row['Số mẫu đoán sai']}/{len(y_test)} mẫu)."
)

# 6. Trực quan hóa: biểu đồ cột so sánh Accuracy
plt.figure(figsize=(8, 5))
colors = ["#2b7bba", "#4caf50", "#ff9800", "#e53935"]
bars = plt.bar(df_ket_qua["Kernel"], df_ket_qua["Accuracy (%)"], color=colors[: len(kernels)])
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.4,
        f"{height:.2f}%",
        ha="center",
        va="bottom",
        fontweight="bold",
    )
plt.ylim(80, 102)
plt.xlabel("Hàm Kernel")
plt.ylabel("Độ chính xác (%)")
plt.title("So sánh độ chính xác mô hình SVM theo các Kernel (Breast Cancer)")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 7. Trực quan hóa ma trận nhầm lẫn của cả 4 kernel
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, kernel in zip(axes.ravel(), kernels):
    acc_val = next(item["Accuracy (%)"] for item in ket_qua if item["Kernel"] == kernel)
    sns.heatmap(
        conf_matrices[kernel],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
    )
    ax.set_xlabel("Giá trị dự đoán")
    ax.set_ylabel("Giá trị thực tế")
    ax.set_title(f"Kernel: {kernel} (Accuracy: {acc_val:.2f}%)")

plt.suptitle("Ma trận nhầm lẫn của SVM theo từng Kernel", fontsize=14)
plt.tight_layout()
plt.show()
