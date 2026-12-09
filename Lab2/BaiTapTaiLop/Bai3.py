# Thư viện 
import numpy as np 
import pandas as pd 
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split 
from sklearn.svm import SVC 
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report 
import seaborn as sns 
import matplotlib.pyplot as plt 

# Tải bộ dữ liệu Iris 
Iris = load_iris()

# coi dữ liệu dưới dạng DataFrame để dễ quan sát
df = pd.DataFrame(
    data=Iris.data,
    columns=Iris.feature_names
)
df['target'] = Iris.target

print("toàn bộ dữ liệu Iris:")
print(df.head(n=150)) # vì Iris có 150 mẫu, nên hiển thị tất cả

X = Iris.data  # Dữ liệu đặc trưng 
y = Iris.target  # Nhãn mục tiêu (0: Ác tính, 1: Lành tính) 
# Chia dữ liệu thành tập huấn luyện và tập kiểm tra 

# def NhapTestSize():
#     x = input("Nhập test_size (ví dụ: 0.2, 0.3, 0.4): ")
#     try:
#         test_size = float(x)
#         if 0 < test_size < 1:
#             return test_size
#         else:
#             print("Vui lòng nhập một số thực trong khoảng (0, 1).")
#             return NhapTestSize()
#     except ValueError:
#         print("Vui lòng nhập một số thực.")
#         return NhapTestSize()

def TestSize(index):
    # random_state=42: đảm bảo kết quả có thể tái lập, test_size=0.2: 20% dữ liệu dùng để kiểm tra
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=index, random_state=42) 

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
    xticklabels=['Setosa', 'Versicolor', 'Virginica'], yticklabels=['Setosa', 'Versicolor', 'Virginica']) 

    plt.xlabel("Giá trị dự đoán với test_size = " + str(index)) 
    plt.ylabel("Giá trị thực tế") 
    plt.title("Ma trận nhầm lẫn của mô hình SVM") 
    plt.show()

if __name__ == "__main__":
    Test = [0.2, 0.3, 0.4, 0.5, 0.6]  # Danh sách các giá trị test_size để thử nghiệm
    for i in range(len(Test)):
        size = Test[i]
        print(f"\nKết quả với test_size = {size}:")
        TestSize(size)
        print("\n" + "-"*50 + "\n")  # In ra dấu phân cách giữa các kết quả