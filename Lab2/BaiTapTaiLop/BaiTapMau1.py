# Thư viện  
import numpy as np 
import pandas as pd 
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report 
import matplotlib.pyplot as plt 
import seaborn as sns 

# Tải dữ liệu Iris 
iris = load_iris() 

# Xem dữ liệu bộ iris
# Chuyển dữ liệu thành DataFrame để dễ xem
df = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)
df['target'] = iris.target  # Thêm cột nhãn (0, 1, 2)

# Hiển thị vài dòng đầu tiên
print("toàn bộ dữ liệu Iris:")
print(df.head(n=150)) # vì Iris có 150 mẫu, nên hiển thị tất cả

# Thông tin tổng quan
# print("\nThông tin dữ liệu:")
# print(df.info())

# Thống kê mô tả
# print("\nThống kê mô tả:")
# print(df.describe())


X = iris.data  # Dữ liệu đặc trưng 
y = iris.target  # Nhãn mục tiêu 

# Chia tập dữ liệu thành tập huấn luyện và tập kiểm tra 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 

# Xây dựng mô hình KNN và chọn K=3 
k = 3 
knn_model = KNeighborsClassifier(n_neighbors=k) 
knn_model.fit(X_train, y_train)  # Huấn luyện mô hình 3 

# visualise
plt.figure(figsize=(10, 8))
for j in range(3):
    plt.scatter(X_train[y_train == j, 0], X_train[y_train == j, 1], label=iris.target_names[j])
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')

plt.title(f'KNN with K={k}')
plt.legend()

# Dự đoán trên tập kiểm tra 
y_pred = knn_model.predict(X_test) 

#Đánh giá mô hình 
accuracy = accuracy_score(y_test, y_pred) 
conf_matrix = confusion_matrix(y_test, y_pred) 

print(f"Độ chính xác của mô hình KNN với K={k}: {accuracy:.2f}") 
print("Ma trận nhầm lẫn:") 
print(conf_matrix) 
print("Báo cáo phân loại:") 
print(classification_report(y_test, y_pred)) 

# Ma trận nhầm lẫn 
plt.figure(figsize=(8, 6)) 

# Vẽ ma trận nhầm lẫn bằng seaborn
# annot=True: hiển thị giá trị trong các ô, 
# cmap="YlGnBu": bảng màu, 
# fmt="d": định dạng số nguyên
# xticklabels=iris.target_names: nhãn trục x,
# yticklabels=iris.target_names: nhãn trục y
sns.heatmap(conf_matrix, annot=True, cmap="YlGnBu", fmt="d", 
xticklabels=iris.target_names, yticklabels=iris.target_names) 

plt.xlabel('Dự đoán') 
plt.ylabel('Thực tế') 
plt.title(f"Ma trận nhầm lẫn của mô hình KNN với K={k}") 
plt.show()