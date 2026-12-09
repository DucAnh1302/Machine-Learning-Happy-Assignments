# Thư viện
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pandas import DataFrame

# Tải dữ liệu
data = load_iris()
X = data.data
y = data.target

# biến lưu kết quả
max_accuracy = 0

# Chia dữ liệu thành tập huấn luyện và tập kiểm tra
cac_cach_chia = ['0.1', '0.2', '0.3', '0.4', '0.5']
for i, test_size in enumerate(cac_cach_chia):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=float(test_size), random_state=42)
    print(f"\nCách chia {i+1}: {test_size}")
    # Khởi tạo và huấn luyện mô hình Decision Tree
    model = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
    model.fit(X_train, y_train)

    # Dự đoán trên tập kiểm tra
    y_pred = model.predict(X_test)

    # Đánh giá mô hình
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Độ chính xác của mô hình: {accuracy*100:.2f}%")
    print("Báo cáo phân loại:\n", classification_report(y_test, y_pred))
    print("Ma trận nhầm lẫn:\n", confusion_matrix(y_test, y_pred))

    import joblib
    # Lưu mô hình vào file. Ví dụ: 'decision_tree_model.pkl'
    joblib.dump(model, 'decision_tree_model.pkl')

    # Tải lại mô hình đã lưu và sử dụng để dự đoán
    loaded_model = joblib.load('decision_tree_model.pkl')

    # Dự đoán trên tập kiểm tra hoặc mẫu mới bất kỳ
    y_pred = loaded_model.predict(X_test)

    # In kết quả dự đoán
    print("Kết quả dự đoán:", y_pred)

    if accuracy > max_accuracy:
        max_accuracy = accuracy
        best_model = model
        best_test_size = test_size

# kết quả tốt nhất
print(f"\nMô hình tốt nhất có độ chính xác: {max_accuracy*100:.2f}% với cách chia dữ liệu: {best_test_size}")