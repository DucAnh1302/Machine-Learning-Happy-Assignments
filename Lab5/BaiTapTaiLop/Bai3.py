# Bài 3. Xác định số thành phần cần thiết với thuật toán LDA trên tập dữ liệu Wine
# Yêu cầu:
# 1. Tải tập dữ liệu Wine từ sklearn.datasets.
# 2. Chuẩn hóa dữ liệu trước khi áp dụng LDA.
# 3. Áp dụng LDA giảm từ 13 chiều xuống số chiều tối thiểu cần thiết để phân biệt tốt nhất các lớp.
# 4. Tính toán và hiển thị tỷ lệ phương sai phân biệt giữ lại của các thành phần trong không gian mới.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Tải tập dữ liệu Wine (178 mẫu, 13 đặc trưng, 3 lớp)
wine = load_wine()
X = wine.data
y = wine.target
target_names = wine.target_names

n_features = X.shape[1]
n_classes = len(np.unique(y))
max_lda_components = min(n_features, n_classes - 1)

print(f"Bộ dữ liệu Wine: {X.shape[0]} mẫu, d = {n_features} đặc trưng, C = {n_classes} lớp")
print(f"Số thành phần phân biệt tối đa của LDA: min(d, C - 1) = min({n_features}, {n_classes} - 1) = {max_lda_components}")

# 2. Chuẩn hóa và chạy LDA với số chiều tối ưu (2 thành phần)
scaler_all = StandardScaler()
X_scaled_all = scaler_all.fit_transform(X)

lda_full = LDA(n_components=max_lda_components)
X_lda_all = lda_full.fit_transform(X_scaled_all, y)
evr = lda_full.explained_variance_ratio_

print("\nTỷ lệ phương sai phân biệt giữa các lớp (Explained Discriminant Variance):")
for idx, ratio in enumerate(evr, start=1):
    print(f"  LD{idx}: {ratio * 100:.2f}% (tích lũy: {evr[:idx].sum() * 100:.2f}%)")

# 3. Kiểm chứng hiệu quả phân lớp trên tập kiểm tra (70% train / 30% test, fit trên tập train)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
sc = StandardScaler()
X_tr_sc = sc.fit_transform(X_train)
X_te_sc = sc.transform(X_test)

ket_qua = []
for k in [1, 2]:
    lda_k = LDA(n_components=k)
    X_tr_k = lda_k.fit_transform(X_tr_sc, y_train)
    X_te_k = lda_k.transform(X_te_sc)

    clf = LogisticRegression(random_state=42)
    clf.fit(X_tr_k, y_train)
    acc = accuracy_score(y_test, clf.predict(X_te_k))
    ket_qua.append(
        {
            "CauHinh": f"LDA {k} chiều (13 -> {k})",
            "PhuongSaiPhanBiet (%)": round(lda_k.explained_variance_ratio_.sum() * 100, 2),
            "Test_Accuracy (%)": round(acc * 100, 2),
        }
    )

clf_orig = LogisticRegression(random_state=42)
clf_orig.fit(X_tr_sc, y_train)
acc_orig = accuracy_score(y_test, clf_orig.predict(X_te_sc))
ket_qua.append(
    {
        "CauHinh": "Dữ liệu gốc (13 chiều)",
        "PhuongSaiPhanBiet (%)": 100.0,
        "Test_Accuracy (%)": round(acc_orig * 100, 2),
    }
)

print("\nĐối chiếu hiệu quả phân lớp với Logistic Regression:")
print(pd.DataFrame(ket_qua).to_string(index=False))

# 4. Trực quan hóa không gian LDA 2 chiều kèm tâm các lớp
plt.figure(figsize=(8.5, 6))
colors = ["#1e88e5", "#43a047", "#e53935"]
for cls_id, (cls_name, color) in enumerate(zip(target_names, colors)):
    mask = y == cls_id
    pts = X_lda_all[mask]
    plt.scatter(pts[:, 0], pts[:, 1], c=color, s=55, alpha=0.8, label=cls_name)
    center = pts.mean(axis=0)
    plt.scatter(center[0], center[1], c=color, s=200, marker="X", edgecolor="k")

plt.xlabel(f"Thành phần phân biệt 1 - LD1 ({evr[0] * 100:.2f}%)")
plt.ylabel(f"Thành phần phân biệt 2 - LD2 ({evr[1] * 100:.2f}%)")
plt.title("Dữ liệu Wine sau khi giảm từ 13 chiều xuống 2 chiều bằng LDA")
plt.legend(title="Lớp rượu")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
