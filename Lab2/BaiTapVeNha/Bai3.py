# Bài 3. Dùng KNN, SVM với tập dữ liệu chữ số (Digits)
# Yêu cầu:
# 1. Tải tập dữ liệu Digits từ sklearn.datasets.
# 2. Chuẩn hóa dữ liệu và phân chia thành tập huấn luyện và tập kiểm tra.
# 3. Huấn luyện lần lượt mô hình KNN, SVM (với kernel là poly và rbf).
# 4. So sánh độ chính xác của hai mô hình và hiển thị ma trận nhầm lẫn (confusion matrix).

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Tải bộ dữ liệu Digits (1797 ảnh chữ số viết tay 8x8 -> 64 đặc trưng, 10 lớp từ 0 đến 9)
digits = load_digits()
X = digits.data
y = digits.target
class_labels = [str(i) for i in range(10)]

print(f"Bộ dữ liệu Digits: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng (ảnh 8x8), {len(class_labels)} lớp (0-9)")

# 2. Chia dữ liệu thành tập huấn luyện (80%) và tập kiểm tra (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Chuẩn hóa dữ liệu (fit trên tập train, transform trên cả train và test)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def ve_ma_tran_nham_lan(cm, tieu_de):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=class_labels,
        yticklabels=class_labels,
    )
    plt.xlabel("Giá trị dự đoán")
    plt.ylabel("Giá trị thực tế")
    plt.title(tieu_de)
    plt.tight_layout()
    plt.show()


def chay_knn(show_plot=True):
    print("\n" + "=" * 60)
    print("MÔ HÌNH KNN TRÊN TẬP DỮ LIỆU DIGITS")
    print("=" * 60)

    k_values = [1, 3, 5, 7, 9]
    best_k = None
    best_acc = -1.0
    best_pred = None

    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_scaled, y_train)
        y_pred = knn.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        print(f"  K = {k} -> Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_pred = y_pred

    macro_f1 = f1_score(y_test, best_pred, average="macro")
    cm = confusion_matrix(y_test, best_pred)

    print(f"\nChọn K tốt nhất: K = {best_k} với độ chính xác: {best_acc * 100:.2f}%")
    print("Ma trận nhầm lẫn:")
    print(cm)
    print("\nBáo cáo phân loại:")
    print(classification_report(y_test, best_pred, target_names=class_labels))

    if show_plot:
        ve_ma_tran_nham_lan(cm, f"Ma trận nhầm lẫn - KNN (K={best_k}, Acc={best_acc * 100:.2f}%)")

    return best_k, best_acc, macro_f1, cm


def chay_svm(kernel_name, show_plot=True):
    print("\n" + "=" * 60)
    print(f"MÔ HÌNH SVM (kernel='{kernel_name}') TRÊN TẬP DỮ LIỆU DIGITS")
    print("=" * 60)

    if kernel_name == "poly":
        svm_model = SVC(kernel="poly", degree=3, C=1.0, gamma="scale", random_state=42)
    else:
        svm_model = SVC(kernel=kernel_name, C=1.0, gamma="scale", random_state=42)

    svm_model.fit(X_train_scaled, y_train)
    y_pred = svm_model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred)

    print(f"Độ chính xác (Accuracy): {acc:.4f} ({acc * 100:.2f}%)")
    print("Ma trận nhầm lẫn:")
    print(cm)
    print("\nBáo cáo phân loại:")
    print(classification_report(y_test, y_pred, target_names=class_labels))

    if show_plot:
        ve_ma_tran_nham_lan(
            cm, f"Ma trận nhầm lẫn - SVM (kernel={kernel_name}, Acc={acc * 100:.2f}%)"
        )

    return acc, macro_f1, cm


def so_sanh_tat_ca():
    best_k, knn_acc, knn_f1, knn_cm = chay_knn(show_plot=False)
    poly_acc, poly_f1, poly_cm = chay_svm("poly", show_plot=False)
    rbf_acc, rbf_f1, rbf_cm = chay_svm("rbf", show_plot=False)

    df_compare = pd.DataFrame(
        [
            {
                "Mô hình": f"KNN (K={best_k})",
                "Accuracy (%)": round(knn_acc * 100, 2),
                "Macro F1": round(knn_f1, 4),
                "Số mẫu sai": int(len(y_test) - np.trace(knn_cm)),
            },
            {
                "Mô hình": "SVM (kernel='poly')",
                "Accuracy (%)": round(poly_acc * 100, 2),
                "Macro F1": round(poly_f1, 4),
                "Số mẫu sai": int(len(y_test) - np.trace(poly_cm)),
            },
            {
                "Mô hình": "SVM (kernel='rbf')",
                "Accuracy (%)": round(rbf_acc * 100, 2),
                "Macro F1": round(rbf_f1, 4),
                "Số mẫu sai": int(len(y_test) - np.trace(rbf_cm)),
            },
        ]
    )

    print("\n" + "=" * 60)
    print("BẢNG SO SÁNH KNN VÀ SVM TRÊN TẬP DỮ LIỆU DIGITS")
    print("=" * 60)
    print(df_compare.to_string(index=False))

    # Biểu đồ cột so sánh Accuracy
    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        df_compare["Mô hình"],
        df_compare["Accuracy (%)"],
        color=["#42a5f5", "#ffa726", "#66bb6a"],
    )
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.25,
            f"{height:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.ylim(90, 101)
    plt.ylabel("Độ chính xác (%)")
    plt.title("So sánh độ chính xác KNN và SVM trên bộ dữ liệu Digits")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    # Hiển thị 3 ma trận nhầm lẫn cạnh nhau
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    danh_sach_cm = [
        (f"KNN (K={best_k}) - {knn_acc * 100:.2f}%", knn_cm),
        (f"SVM (poly) - {poly_acc * 100:.2f}%", poly_cm),
        (f"SVM (rbf) - {rbf_acc * 100:.2f}%", rbf_cm),
    ]
    for ax, (title, cm) in zip(axes, danh_sach_cm):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            xticklabels=class_labels,
            yticklabels=class_labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")

    plt.suptitle("So sánh Ma trận nhầm lẫn trên bộ dữ liệu Digits", fontsize=14)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    while True:
        print("\nChọn mô hình để thực nghiệm trên tập Digits:")
        print("1. Mô hình KNN (thử K = 1, 3, 5, 7, 9)")
        print("2. Mô hình SVM với kernel = poly")
        print("3. Mô hình SVM với kernel = rbf")
        print("4. So sánh tổng hợp cả 3 mô hình")
        print("0. Thoát chương trình")
        choice = input("Nhập lựa chọn (1/2/3/4/0): ").strip()

        if choice == "1":
            chay_knn(show_plot=True)
        elif choice == "2":
            chay_svm("poly", show_plot=True)
        elif choice == "3":
            chay_svm("rbf", show_plot=True)
        elif choice == "4":
            so_sanh_tat_ca()
        elif choice == "0":
            print("Thoát chương trình.")
            break
        else:
            print("Lựa chọn không hợp lệ. Vui lòng thử lại.")
