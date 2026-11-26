# Bài 1. Thay đổi điều kiện sinh dữ liệu, ví dụ tăng độ nhiễu để kiểm tra độ chính xác của mô hình.
# Mục tiêu:
# 1. Khảo sát ảnh hưởng của các mức độ nhiễu (noise level) khác nhau đến trọng số w1, w0, MSE và R^2 Score.
# 2. Khảo sát ảnh hưởng của số lượng mẫu (kích thước dữ liệu) khi sinh dữ liệu có nhiễu.
# 3. Khảo sát ảnh hưởng của các điểm ngoại lai (outliers) đối với mô hình hồi quy tuyến tính.

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def KhaoSatDoNhieu():
    """
    Thí nghiệm 1: Khảo sát ảnh hưởng của việc tăng độ lệch chuẩn của nhiễu (noise)
    Phương trình gốc: y = 25 * X + 100 + epsilon (epsilon ~ N(0, sigma^2))
    """
    print("\n" + "="*60)
    print("--- THÍ NGHIỆM 1: KHẢO SÁT ẢNH HƯỞNG CỦA CÁC MỨC ĐỘ NHIỄU (NOISE) ---")
    print("="*60)

    np.random.seed(42)
    n_samples = 500
    # Biến độc lập X: diện tích nhà từ 30m2 đến 200m2
    X = np.random.uniform(30, 200, n_samples).reshape(-1, 1)

    # Danh sách các mức độ lệch chuẩn của nhiễu (sigma)
    noise_levels = [0, 50, 150, 300, 600, 1000]
    results = []

    plt.figure(figsize=(15, 10))

    for i, noise_std in enumerate(noise_levels, 1):
        # Sinh nhiễu tuân theo phân phối chuẩn N(0, noise_std^2)
        noise = np.random.normal(0, noise_std, n_samples)
        # Giả định: Giá bán = 25 * Diện tích + 100 + nhiễu
        y = 25 * X.flatten() + 100 + noise

        # Chia dữ liệu thành tập Train (80%) và Test (20%)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Xây dựng và huấn luyện mô hình Linear Regression
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Dự đoán trên tập kiểm tra
        y_pred = model.predict(X_test)

        # Tính toán các chỉ số đánh giá
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        w1 = model.coef_[0]
        w0 = model.intercept_

        results.append({
            'Noise (sigma)': noise_std,
            'Trọng số w1 (Gốc: 25)': round(w1, 2),
            'Hệ số w0 (Gốc: 100)': round(w0, 2),
            'MSE': round(mse, 2),
            'RMSE': round(rmse, 2),
            'R2 Score': round(r2, 4)
        })

        # Vẽ đồ thị con minh họa từng mức độ nhiễu
        plt.subplot(2, 3, i)
        plt.scatter(X_test, y_test, color='blue', alpha=0.5, label='Dữ liệu Test')
        plt.plot(X_test, y_pred, color='red', linewidth=2, label='Đường hồi quy')
        plt.title(f'Nhiễu sigma = {noise_std}\nR2 = {r2:.4f} | MSE = {mse:.0f}')
        plt.xlabel('Diện tích (m2)')
        plt.ylabel('Giá bán (Triệu VND)')
        plt.legend(loc='upper left', fontsize=8)
        plt.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

    # In bảng tổng hợp kết quả
    df_results = pd.DataFrame(results)
    print("\nBảng tổng hợp kết quả khi thay đổi độ nhiễu:")
    print(df_results.to_string(index=False))

    # Vẽ biểu đồ trực quan hóa mối liên hệ giữa Độ nhiễu và R2 Score / MSE
    fig, ax1 = plt.subplots(figsize=(10, 5))

    color = 'tab:blue'
    ax1.set_xlabel('Độ lệch chuẩn của nhiễu (Noise Sigma)', fontsize=12)
    ax1.set_ylabel('R2 Score (Độ tương thích)', color=color, fontsize=12)
    ax1.plot(df_results['Noise (sigma)'], df_results['R2 Score'], marker='o', color=color, linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim(-0.1, 1.05)
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('MSE (Mean Squared Error)', color=color, fontsize=12)
    ax2.plot(df_results['Noise (sigma)'], df_results['MSE'], marker='s', color=color, linewidth=2, linestyle='--')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Mối tương quan giữa Độ nhiễu và Độ chính xác của mô hình', fontsize=14)
    plt.tight_layout()
    plt.show()

    print("\n>>> Nhận xét Thí nghiệm 1:")
    print("- Khi độ nhiễu = 0 (dữ liệu lý tưởng): R^2 = 1.0000, MSE = 0.0, mô hình tìm lại chính xác w1 = 25, w0 = 100.")
    print("- Khi độ nhiễu tăng dần: R^2 Score giảm mạnh (từ 1.00 xuống ~0.50 khi sigma=1000), trong khi MSE tăng theo bình phương độ lệch chuẩn nhiễu.")
    print("- Tuy nhiên, các hệ số hồi quy (w1, w0) vẫn dao động quanh giá trị thực tế nhờ tính chất không chệch (unbiased) của phương pháp bình phương tối thiểu (OLS).")

def KhaoSatSoLuongMau():
    """
    Thí nghiệm 2: Giữ cố định độ nhiễu, thay đổi số lượng mẫu sinh dữ liệu (Sample Sizes)
    để quan sát sự hội tụ của hệ số hồi quy theo Luật số lớn.
    """
    print("\n" + "="*60)
    print("--- THÍ NGHIỆM 2: KHẢO SÁT ẢNH HƯỞNG CỦA SỐ LƯỢNG MẪU DỮ LIỆU ---")
    print("="*60)

    sample_sizes = [20, 50, 100, 500, 1000, 5000]
    fixed_noise_std = 300 # Giữ nguyên độ nhiễu chuẩn
    results_samples = []

    np.random.seed(42)

    for n in sample_sizes:
        X = np.random.uniform(30, 200, n).reshape(-1, 1)
        noise = np.random.normal(0, fixed_noise_std, n)
        y = 25 * X.flatten() + 100 + noise

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results_samples.append({
            'Số lượng mẫu (N)': n,
            'Số mẫu Train': len(X_train),
            'Số mẫu Test': len(X_test),
            'Trọng số w1': round(model.coef_[0], 2),
            'Hệ số chặn w0': round(model.intercept_, 2),
            'MSE': round(mse, 2),
            'R2 Score': round(r2, 4)
        })

    df_samples = pd.DataFrame(results_samples)
    print("\nBảng tổng hợp kết quả khi thay đổi số lượng mẫu:")
    print(df_samples.to_string(index=False))

    print("\n>>> Nhận xét Thí nghiệm 2:")
    print("- Khi số lượng mẫu nhỏ (N=20, 50), do kích thước mẫu hạn chế nên ước lượng w1 và w0 có độ biến động cao so với giá trị thực.")
    print("- Khi số lượng mẫu tăng lên (N=500 đến 5000), ước lượng các hệ số hội tụ chặt chẽ về giá trị thực (w1 -> 25, w0 -> 100), chứng minh định lý số lớn.")

def KhaoSatNgoaiLai():
    """
    Thí nghiệm 3: Khảo sát ảnh hưởng của các điểm ngoại lai (Outliers) đối với mô hình.
    """
    print("\n" + "="*60)
    print("--- THÍ NGHIỆM 3: KHẢO SÁT ẢNH HƯỞNG CỦA ĐIỂM NGOẠI LAI (OUTLIERS) ---")
    print("="*60)

    np.random.seed(42)
    n_samples = 100
    X = np.random.uniform(30, 150, n_samples).reshape(-1, 1)
    noise = np.random.normal(0, 100, n_samples)
    y_clean = 25 * X.flatten() + 100 + noise

    # Tạo tập dữ liệu bị nhiễm ngoại lai (Outliers: 5 ngôi nhà có giá bán bất thường)
    X_outlier = X.copy()
    y_outlier = y_clean.copy()
    outlier_indices = [5, 20, 45, 70, 85]
    # Ví dụ: Nhà 40m2 nhưng giá trên trời 7000 triệu, hoặc nhà 140m2 bán phá giá 300 triệu
    y_outlier[outlier_indices] = [6500, 7200, 8000, 400, 300]

    # Huấn luyện mô hình sạch
    model_clean = LinearRegression()
    model_clean.fit(X, y_clean)
    y_pred_clean = model_clean.predict(X)

    # Huấn luyện mô hình bị ảnh hưởng bởi Outliers
    model_outlier = LinearRegression()
    model_outlier.fit(X_outlier, y_outlier)
    y_pred_outlier = model_outlier.predict(X_outlier)

    print(f"Mô hình dữ liệu sạch:       y = {model_clean.coef_[0]:.2f}*x + {model_clean.intercept_:.2f} | R2 = {r2_score(y_clean, y_pred_clean):.4f}")
    print(f"Mô hình dính Outliers:      y = {model_outlier.coef_[0]:.2f}*x + {model_outlier.intercept_:.2f} | R2 = {r2_score(y_outlier, y_pred_outlier):.4f}")

    # Vẽ biểu đồ so sánh
    plt.figure(figsize=(10, 6))
    plt.scatter(X, y_clean, color='blue', alpha=0.5, label='Dữ liệu bình thường')
    plt.scatter(X[outlier_indices], y_outlier[outlier_indices], color='red', s=100, marker='X', label='Điểm ngoại lai (Outliers)')
    plt.plot(X, y_pred_clean, color='green', linewidth=2, label=f'Đường hồi quy sạch (w1={model_clean.coef_[0]:.2f})')
    plt.plot(X, y_pred_outlier, color='orange', linewidth=2, linestyle='--', label=f'Đường hồi quy có Outliers (w1={model_outlier.coef_[0]:.2f})')
    plt.title('Tác động của Điểm Ngoại Lai (Outliers) đến Đường Hồi Quy Tuyến Tính')
    plt.xlabel('Diện tích (m2)')
    plt.ylabel('Giá bán (Triệu VND)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

    print("\n>>> Nhận xét Thí nghiệm 3:")
    print("- Chỉ cần một số lượng rất nhỏ các điểm ngoại lai (5/100 mẫu) đã làm đường hồi quy bị kéo lệch rõ rệt.")
    print("- Điều này chứng minh rằng Hồi quy tuyến tính (Linear Regression) rất nhạy cảm với Outliers, đòi hỏi phải thực hiện tiền xử lý và làm sạch dữ liệu trước khi huấn luyện.")

if __name__ == "__main__":
    KhaoSatDoNhieu()
    KhaoSatSoLuongMau()
    KhaoSatNgoaiLai()
