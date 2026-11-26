# Bài 3. Hồi quy tuyến tính với tập dữ liệu giá nhà ở (Boston Housing)
# Mô tả: Sử dụng thuật toán Linear Regression để dự đoán giá nhà dựa trên một số thuộc tính.
# Yêu cầu:
# 1. Tải tập dữ liệu Boston Housing (từ file csv cục bộ trong dataset_Bai3 hoặc từ kho lưu trữ CMU/Kaggle).
# 2. Phân chia dữ liệu thành tập huấn luyện (Train) và tập kiểm tra (Test).
# 3. Huấn luyện mô hình hồi quy tuyến tính trên tập huấn luyện và dự đoán trên tập kiểm tra.
# 4. Tính toán các chỉ số đánh giá: MSE (Mean Squared Error), RMSE, MAE và R² score cho tập kiểm tra.
# 5. Trực quan hóa kết quả thực tế vs dự đoán và biểu đồ đóng góp của các hệ số đặc trưng.

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def LoadBostonHousingDataset():
    """
    Tải bộ dữ liệu Boston Housing:
    - Ưu tiên 1: Đọc từ file csv có sẵn trong thư mục dataset_Bai3/BostonHousing.csv
    - Ưu tiên 2: Tải trực tiếp từ nguồn lưu trữ chuẩn của CMU (Carnegie Mellon University)
    - Ưu tiên 3: Sử dụng fetch từ scikit-learn nếu là phiên bản cũ
    """
    csv_file = Path(__file__).parent / 'dataset_Bai3' / 'BostonHousing.csv'

    if csv_file.exists():
        print(f"-> Đang tải dữ liệu từ file cục bộ: {csv_file}")
        df = pd.read_csv(csv_file)
        return df

    # Fallback nếu chưa có file csv cục bộ
    try:
        print("-> File cục bộ chưa có, đang tải từ nguồn trực tuyến CMU...")
        data_url = "http://lib.stat.cmu.edu/datasets/boston"
        raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)
        data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
        target = raw_df.values[1::2, 2]
        feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
        df = pd.DataFrame(data, columns=feature_names)
        df['MEDV'] = target

        # Lưu lại file cục bộ cho các lần chạy sau
        os.makedirs(csv_file.parent, exist_ok=True)
        df.to_csv(csv_file, index=False)
        print(f"-> Đã lưu dữ liệu vào: {csv_file}")
        return df
    except Exception as e:
        print(f"Lỗi khi tải từ CMU: {e}")
        raise RuntimeError("Không thể tải bộ dữ liệu Boston Housing.")

def HoiQuyDonBien(df):
    """
    Phần 1: Hồi quy tuyến tính đơn biến dùng đặc trưng quan trọng nhất: RM (Số phòng trung bình)
    để dự đoán MEDV (Giá nhà trung bình - nghìn USD).
    """
    print("\n" + "="*70)
    print("--- PHẦN 1: HỒI QUY TUYẾN TÍNH ĐƠN BIẾN (DỰA TRÊN SỐ PHÒNG RM) ---")
    print("="*70)

    X_simple = df[['RM']]
    y = df['MEDV']

    # Chia dữ liệu 80% Train, 20% Test
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
        X_simple, y, test_size=0.2, random_state=42
    )

    # Huấn luyện mô hình đơn biến
    model_simple = LinearRegression()
    model_simple.fit(X_train_s, y_train_s)

    # Dự đoán trên tập kiểm tra
    y_pred_s = model_simple.predict(X_test_s)

    # Đánh giá các chỉ số
    mse_s = mean_squared_error(y_test_s, y_pred_s)
    r2_s = r2_score(y_test_s, y_pred_s)

    print(f"Hệ số góc (Slope w_RM): {model_simple.coef_[0]:.4f}")
    print(f"Hệ số chặn (Intercept w0): {model_simple.intercept_:.4f}")
    print(f"Phương trình hồi quy: Giá nhà (MEDV) = {model_simple.coef_[0]:.2f} * (Số phòng) + ({model_simple.intercept_:.2f})")
    print(f"Mean Squared Error (MSE): {mse_s:.4f}")
    print(f"R^2 Score: {r2_s:.4f} ({r2_s*100:.2f}%)")

    return model_simple, X_test_s, y_test_s, y_pred_s

def HoiQuyDaBien(df):
    """
    Phần 2: Hồi quy tuyến tính đa biến với đầy đủ các đặc trưng của bộ dữ liệu Boston Housing.
    """
    print("\n" + "="*70)
    print("--- PHẦN 2: HỒI QUY TUYẾN TÍNH ĐA BIẾN (FULL CÁC THUỘC TÍNH) ---")
    print("="*70)

    # Các biến độc lập (13 features) và biến mục tiêu (MEDV: Giá nhà tính theo $1000)
    features = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
    X = df[features]
    y = df['MEDV']

    # 1. Phân chia dữ liệu thành tập huấn luyện và tập kiểm tra (80% Train - 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Kích thước tập huấn luyện (Train): {X_train.shape[0]} mẫu ({X_train.shape[0]/len(df)*100:.0f}%)")
    print(f"Kích thước tập kiểm tra (Test):      {X_test.shape[0]} mẫu ({X_test.shape[0]/len(df)*100:.0f}%)")

    # 2. Xây dựng và huấn luyện mô hình Hồi quy tuyến tính
    model_multi = LinearRegression()
    model_multi.fit(X_train, y_train)

    # 3. Dự đoán trên tập kiểm tra
    y_pred = model_multi.predict(X_test)

    # 4. Tính toán các chỉ số đánh giá theo yêu cầu đề bài
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n--- KẾT QUẢ HUẤN LUYỆN MÔ HÌNH HỒI QUY ĐA BIẾN ---")
    print(f"Hệ số chặn (Intercept w0): {model_multi.intercept_:.4f}")
    print("\nTrọng số các hệ số hồi quy (Coefficients):")
    coef_df = pd.DataFrame({
        'Đặc trưng': features,
        'Hệ số hồi quy (w)': model_multi.coef_
    }).sort_values(by='Hệ số hồi quy (w)', ascending=False)
    print(coef_df.to_string(index=False))

    print("\n--- CÁC CHỈ SỐ ĐÁNH GIÁ TRÊN TẬP KIỂM TRA (TEST SET) ---")
    print(f"Mean Squared Error (MSE):             {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE):        {rmse:.4f} ($1,000)")
    print(f"Mean Absolute Error (MAE):             {mae:.4f} ($1,000)")
    print(f"R^2 Score (Hệ số xác định):           {r2:.4f} ({r2*100:.2f}%)")

    # Dự đoán thử một ngôi nhà cụ thể
    sample_house = pd.DataFrame([X_test.iloc[0]], columns=features)
    actual_price = y_test.iloc[0]
    pred_price = model_multi.predict(sample_house)[0]
    print(f"\nDự đoán thử nghiệm căn nhà đầu tiên của tập Test:")
    print(f"-> Giá thực tế:  ${actual_price * 1000:,.0f} ({actual_price:.2f})")
    print(f"-> Giá dự đoán:  ${pred_price * 1000:,.0f} ({pred_price:.2f})")
    print(f"-> Sai lệch:     ${abs(actual_price - pred_price) * 1000:,.0f}")

    return model_multi, features, coef_df, X_test, y_test, y_pred, mse, r2

def TrucQuanHoa(df, model_simple, X_test_s, y_test_s, y_pred_s, coef_df, y_test, y_pred):
    """
    Trực quan hóa đồ thị phân tích toàn diện:
    1. Đồ thị hồi quy đơn biến (RM vs MEDV)
    2. Đồ thị so sánh Giá trị thực tế vs Giá trị dự đoán (đa biến)
    3. Biểu đồ thanh biểu diễn trọng số của từng đặc trưng
    """
    fig = plt.figure(figsize=(18, 5))

    # Đồ thị 1: Hồi quy đơn biến RM vs MEDV
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.scatter(X_test_s, y_test_s, color='blue', alpha=0.6, label='Dữ liệu Test thực tế')
    ax1.plot(X_test_s, y_pred_s, color='red', linewidth=2, label='Đường hồi quy đơn biến')
    ax1.set_title('Hồi quy đơn biến: Số phòng (RM) vs Giá nhà (MEDV)', fontsize=12)
    ax1.set_xlabel('Số phòng trung bình (RM)', fontsize=11)
    ax1.set_ylabel('Giá nhà (MEDV - $1,000)', fontsize=11)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Đồ thị 2: Thực tế vs Dự đoán (Đa biến)
    ax2 = fig.add_subplot(1, 3, 2)
    sns.scatterplot(x=y_test, y=y_pred, color='purple', alpha=0.7, ax=ax2, label='Mẫu dự đoán')
    # Đường phân giác lý tưởng y = x
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax2.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2, label='Đường lý tưởng (y_pred = y_test)')
    ax2.set_title('Giá trị thực tế vs Giá trị dự đoán (Đa biến)', fontsize=12)
    ax2.set_xlabel('Giá nhà thực tế (MEDV - $1,000)', fontsize=11)
    ax2.set_ylabel('Giá nhà dự đoán (MEDV - $1,000)', fontsize=11)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)

    # Đồ thị 3: Đóng góp của các hệ số hồi quy (Coefficients)
    ax3 = fig.add_subplot(1, 3, 3)
    colors = ['green' if w > 0 else 'crimson' for w in coef_df['Hệ số hồi quy (w)']]
    sns.barplot(x='Hệ số hồi quy (w)', y='Đặc trưng', data=coef_df, hue='Đặc trưng', palette=colors, legend=False, ax=ax3)
    ax3.set_title('Mức độ ảnh hưởng của các đặc trưng (Coefficients)', fontsize=12)
    ax3.set_xlabel('Trọng số hệ số hồi quy', fontsize=11)
    ax3.set_ylabel('Đặc trưng', fontsize=11)
    ax3.axvline(0, color='black', linewidth=0.8)
    ax3.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Tải dữ liệu Boston Housing
    df_boston = LoadBostonHousingDataset()
    print("\n--- THÔNG TIN 5 DÒNG ĐẦU BỘ DỮ LIỆU BOSTON HOUSING ---")
    print(df_boston.head())
    print("\nThông tin tổng quát dữ liệu:")
    print(df_boston.info())

    # Chạy hồi quy đơn biến
    model_s, X_test_s, y_test_s, y_pred_s = HoiQuyDonBien(df_boston)

    # Chạy hồi quy đa biến
    model_m, features, coef_df, X_test, y_test, y_pred, mse, r2 = HoiQuyDaBien(df_boston)

    # Trực quan hóa
    TrucQuanHoa(df_boston, model_s, X_test_s, y_test_s, y_pred_s, coef_df, y_test, y_pred)
