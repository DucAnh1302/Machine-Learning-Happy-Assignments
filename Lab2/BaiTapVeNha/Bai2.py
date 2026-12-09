# Bài 2. Tìm hiểu sử dụng GridSearchCV để tìm siêu tham số tối ưu cho mô hình SVM
# Bộ dữ liệu: Breast Cancer (sklearn.datasets)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import datasets
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Tải dữ liệu Breast Cancer
cancer = datasets.load_breast_cancer()
X = cancer.data
y = cancer.target
target_names = ["Malignant", "Benign"]

# 2. Chia dữ liệu 80% train / 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Huấn luyện mô hình SVM mặc định để làm mốc so sánh
default_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
    ]
)
default_pipeline.fit(X_train, y_train)
y_pred_default = default_pipeline.predict(X_test)
acc_default = accuracy_score(y_test, y_pred_default)
f1_default = f1_score(y_test, y_pred_default, average="weighted")

print("=" * 60)
print("MÔ HÌNH SVM MẶC ĐỊNH (kernel='rbf', C=1.0, gamma='scale')")
print("=" * 60)
print(f"Độ chính xác trên tập Test: {acc_default:.4f} ({acc_default * 100:.2f}%)")
print(f"Weighted F1-score:          {f1_default:.4f}")

# 4. Thiết lập Pipeline và lưới siêu tham số cho GridSearchCV
# Dùng Pipeline để StandardScaler được fit riêng trong từng fold của Cross-Validation
pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("svm", SVC(random_state=42)),
    ]
)

param_grid = [
    {
        "svm__kernel": ["linear"],
        "svm__C": [0.01, 0.1, 1, 10, 100],
    },
    {
        "svm__kernel": ["rbf"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    },
    {
        "svm__kernel": ["poly"],
        "svm__C": [0.1, 1, 10],
        "svm__degree": [2, 3, 4],
        "svm__gamma": ["scale", 0.01, 0.1],
    },
]

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=0,
)

print("\nĐang chạy GridSearchCV (5-fold Cross-Validation)...")
grid_search.fit(X_train, y_train)

# 5. In ra bộ tham số tốt nhất và top 5 cấu hình từ kết quả CV
print("\n" + "=" * 60)
print("KẾT QUẢ GRIDSEARCHCV")
print("=" * 60)
print("Bộ siêu tham số tối ưu:", grid_search.best_params_)
print(f"Độ chính xác trung bình CV (5-fold): {grid_search.best_score_:.4f} ({grid_search.best_score_ * 100:.2f}%)")

cv_results = pd.DataFrame(grid_search.cv_results_)
top5 = cv_results.sort_values(by="rank_test_score").head(5)[
    ["rank_test_score", "mean_test_score", "std_test_score", "params"]
]
print("\nTop 5 cấu hình có điểm CV cao nhất:")
for _, row in top5.iterrows():
    print(
        f"  Hạng {int(row['rank_test_score'])}: "
        f"CV Accuracy = {row['mean_test_score'] * 100:.2f}% (+/- {row['std_test_score'] * 100:.2f}%) | "
        f"{row['params']}"
    )

# 6. Đánh giá mô hình tốt nhất trên tập Test
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
acc_best = accuracy_score(y_test, y_pred_best)
f1_best = f1_score(y_test, y_pred_best, average="weighted")
cm_best = confusion_matrix(y_test, y_pred_best)

print("\n" + "=" * 60)
print("SO SÁNH TRÊN TẬP TEST: MẶC ĐỊNH VS TỐI ƯU GRIDSEARCHCV")
print("=" * 60)
print(f"SVM mặc định:  Accuracy = {acc_default * 100:.2f}% | Weighted F1 = {f1_default:.4f}")
print(f"SVM tối ưu:    Accuracy = {acc_best * 100:.2f}% | Weighted F1 = {f1_best:.4f}")
print("\nMa trận nhầm lẫn của mô hình tối ưu:")
print(cm_best)
print("\nBáo cáo phân loại của mô hình tối ưu:")
print(classification_report(y_test, y_pred_best, target_names=target_names))

# 7. Trực quan hóa: Heatmap điểm CV của kernel RBF theo C và gamma
rbf_results = cv_results[cv_results["param_svm__kernel"] == "rbf"].copy()
rbf_results["gamma_str"] = rbf_results["param_svm__gamma"].astype(str)
pivot_rbf = rbf_results.pivot(
    index="param_svm__C", columns="gamma_str", values="mean_test_score"
)
# Sắp xếp cột gamma theo thứ tự dễ nhìn
gamma_order = ["0.001", "0.01", "0.1", "auto", "scale"]
pivot_rbf = pivot_rbf[[g for g in gamma_order if g in pivot_rbf.columns]]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(pivot_rbf * 100, annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[0])
axes[0].set_title("Điểm CV (%) của SVM (kernel='rbf') theo C và gamma")
axes[0].set_xlabel("gamma")
axes[0].set_ylabel("C")

sns.heatmap(
    cm_best,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names,
    ax=axes[1],
)
axes[1].set_title(f"Ma trận nhầm lẫn SVM tối ưu (Test Acc: {acc_best * 100:.2f}%)")
axes[1].set_xlabel("Giá trị dự đoán")
axes[1].set_ylabel("Giá trị thực tế")

plt.tight_layout()
plt.show()
