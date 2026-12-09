# Thư viện 
import numpy as np 
import pandas as pd 
from sklearn import datasets 
from sklearn.model_selection import train_test_split 
from sklearn.svm import SVC 
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report 
import seaborn as sns 
import matplotlib.pyplot as plt 

# Tải bộ dữ liệu Breast Cancer 
cancer = datasets.load_breast_cancer() 

# breast_cancer.data: dữ liệu đặc trưng về các mẫu ung thư vú, breast_cancer.target: nhãn (0: Ác tính, 1: Lành tính)

# coi dữ liệu dưới dạng DataFrame để dễ quan sát
df = pd.DataFrame(
    data=cancer.data,
    columns=cancer.feature_names
)
df['target'] = cancer.target  # Thêm cột nhãn (0: Ác tính, 1: Lành tính)

print("toàn bộ dữ liệu Breast Cancer:")
print(df.head(n=569)) # vì Breast Cancer có 569 mẫu, nên hiển thị tất cả

X = cancer.data  # Dữ liệu đặc trưng 
y = cancer.target  # Nhãn mục tiêu (0: Ác tính, 1: Lành tính) 
# Chia dữ liệu thành tập huấn luyện và tập kiểm tra 

# random_state=42: đảm bảo kết quả có thể tái lập, test_size=0.2: 20% dữ liệu dùng để kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 

# Chuẩn hóa dữ liệu 
scaler = StandardScaler() 
X_train = scaler.fit_transform(X_train) 
X_test = scaler.transform(X_test) 

# Xây dựng mô hình SVM với kernel RBF 
svm_model = SVC(kernel='rbf', C=1, gamma='scale')  # C và gamma là các siêu tham số 
svm_model.fit(X_train, y_train)  # Huấn luyện mô hình 

# Dự đoán trên tập kiểm tra 
y_pred = svm_model.predict(X_test) 

# Đánh giá mô hình 
accuracy = accuracy_score(y_test, y_pred) 
conf_matrix = confusion_matrix(y_test, y_pred) 

print(f"Độ chính xác của mô hình SVM: {accuracy:.2f}") 
print("Ma trận nhầm lẫn:") 
print(conf_matrix) 
print("Báo cáo phân loại:") 
print(classification_report(y_test, y_pred)) 
# Trực quan hóa ma trận nhầm lẫn 
plt.figure(figsize=(8, 6)) 
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", 
xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign']) 

plt.xlabel("Giá trị dự đoán") 
plt.ylabel("Giá trị thực tế") 
plt.title("Ma trận nhầm lẫn của mô hình SVM") 
plt.show()