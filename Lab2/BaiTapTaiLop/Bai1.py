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


X = iris.data  # Dữ liệu đặc trưng 
y = iris.target  # Nhãn mục tiêu 

# Chia tập dữ liệu thành tập huấn luyện và tập kiểm tra 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 

def CauA():
    # Xây dựng mô hình KNN và Tìm cách chọn K tốt nhất bằng cách thử các giá trị K từ 1 đến 10
    k_values = range(1, 11)
    accuracies = []

    for k in k_values:
        knn_model = KNeighborsClassifier(n_neighbors=k)
        knn_model.fit(X_train, y_train)
        y_pred = knn_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        accuracies.append(accuracy)
        print(f"Độ chính xác của mô hình KNN với K={k}: {accuracy:.2f}")

    # Chọn K có độ chính xác cao nhất
    best_k = k_values[accuracies.index(max(accuracies))]
    print(f"K tốt nhất: {best_k} với độ chính xác: {max(accuracies):.2f}")

    # Sử dụng K tốt nhất để xây dựng mô hình
    k = best_k
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train, y_train)
    y_pred = knn_model.predict(X_test)

    # Đánh giá mô hình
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

def CauB():
    # Chuẩn hóa dữ liệu đầu vào để tránh ảnh hưởng của các đặc trưng có đơn vị hoặc phạm vi khác nhau. 
    # Sử dụng StandardScaler để chuẩn hóa dữ liệu.

    # In dữ liệu gốc ra
    print("Dữ liệu gốc:")
    print(X_train)

    # Chuẩn hóa dữ liệu
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Dữ liệu sau khi chuẩn hóa:")
    print(X_train_scaled)

    # Sử dụng dữ liệu đã chuẩn hóa để xây dựng mô hình
    k = 3
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train_scaled, y_train)
    y_pred = knn_model.predict(X_test_scaled)

    # Đánh giá mô hình
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    print(f"Độ chính xác của mô hình KNN sau khi chuẩn hóa: {accuracy:.2f}")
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

def CauC():
    # Thực nghiệm với tính khoảng cách khác nhau như Manhattan, Euclidean, và Minkowski.
    distance_metrics = ['euclidean', 'manhattan', 'minkowski']

    # euclidean: e = sqrt(sum((x_i - y_i)^2))
    # manhattan: m = sum(|x_i - y_i|)
    # minkowski: p = (sum(|x_i - y_i|^p))^(1/p), với p=3 trong trường hợp này
    for metric in distance_metrics:
        print(f"\nSử dụng khoảng cách: {metric}")
        k = 3
        knn_model = KNeighborsClassifier(n_neighbors=k, metric=metric)
        knn_model.fit(X_train, y_train)
        y_pred = knn_model.predict(X_test)

        # Đánh giá mô hình
        accuracy = accuracy_score(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)
        print(f"Độ chính xác của mô hình KNN với K={k} và khoảng cách {metric}: {accuracy:.2f}")
        print("Ma trận nhầm lẫn:")
        print(conf_matrix)
        print("Báo cáo phân loại:")
        print(classification_report(y_test, y_pred))

        # Ma trận nhầm lẫn
        plt.figure(figsize=(8, 6))

        # Vẽ ma trận nhầm lẫn bằng seaborn
        sns.heatmap(conf_matrix, annot=True, cmap="YlGnBu", fmt="d",
                    xticklabels=iris.target_names, yticklabels=iris.target_names)

        plt.xlabel('Dự đoán')
        plt.ylabel('Thực tế')
        plt.title(f"Ma trận nhầm lẫn của mô hình KNN với K={k} và khoảng cách {metric}")
        plt.show()

if __name__ == "__main__":
    while True:
        print("\nChọn bài tập để thực hiện:")
        print("1. Thực nghiệm với các giá trị K khác nhau để tìm ra giá trị K tối ưu. ")
        print("2. Chuẩn hóa dữ liệu đầu vào để tránh ảnh hưởng của các đặc trưng có đơn vị hoặc phạm vi khác nhau.")
        print("3. Thực nghiệm với các đơn vị tính khoảng cách khác nhau như khoảng cách Manhattan, Minkowski để xem sự thay đổi trong hiệu quả của mô hình. ")
        print("0. Thoát chương trình.")
        choice = input("Nhập lựa chọn (1/2/3/0): ")

        if choice == '1':
            CauA()
        elif choice == '2':
            CauB()
        elif choice == '3':
            CauC()
        elif choice == '0':
            print("Thoát chương trình.")
            break
        else:
            print("Lựa chọn không hợp lệ. Vui lòng thử lại.")