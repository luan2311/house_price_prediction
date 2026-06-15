import os
import sys
import re
import pandas as pd
import numpy as np

# Đảm bảo hiển thị tiếng Việt trên terminal
sys.stdout.reconfigure(encoding='utf-8')

RAW_DATA_PATH = os.path.join('Datasets', 'VN_housing_dataset.csv')
CLEAN_DATA_PATH = os.path.join('Datasets', 'data_clean.csv')

def lay_so(x):
    if pd.isna(x):
        return np.nan
    s = str(x).replace(',', '.')           # đổi dấu phẩy thập phân thành chấm
    found = re.findall(r'\d+\.?\d*', s)
    return float(found[0]) if found else np.nan

def parse_gia_per_m2(x):
    if pd.isna(x):
        return np.nan
    s = str(x)
    found = re.findall(r'[\d.,]+', s)      # lấy cụm số
    if not found:
        return np.nan
    so = found[0]

    if 'tỷ' in s:                          # vd "1,96 tỷ/m²"
        val = float(so.replace('.', '').replace(',', '.'))
        return val * 1000                  # 1 tỷ = 1000 triệu
    elif 'triệu' in s:                     # vd "86,96 triệu/m²"
        val = float(so.replace('.', '').replace(',', '.'))
        return val
    elif 'đ' in s:                         # vd "247.787 đ/m²"
        val = float(so.replace('.', '').replace(',', ''))
        return val / 1_000_000             # đổi đồng -> triệu
    return np.nan

def apply_iqr(data, cot, he_so=1.5):
    Q1 = data[cot].quantile(0.25)
    Q3 = data[cot].quantile(0.75)
    IQR = Q3 - Q1
    can_duoi = Q1 - he_so * IQR
    can_tren = Q3 + he_so * IQR
    print(f" - [{cot}] Giữ lại khoảng (IQR {he_so}): {can_duoi:.2f} -> {can_tren:.2f}")
    return data[(data[cot] >= can_duoi) & (data[cot] <= can_tren)]

def main():
    print("=========================================================")
    print(" TIỀN XỬ LÝ DỮ LIỆU VÀ ĐIỀU CHỈNH OUTLIERS NÂNG CAO")
    print("=========================================================")

    if not os.path.exists(RAW_DATA_PATH):
        print(f"LỖI: Không tìm thấy file dữ liệu gốc tại '{RAW_DATA_PATH}'!")
        sys.exit(1)

    print(f"Đang đọc dữ liệu từ {RAW_DATA_PATH}...")
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Kích thước ban đầu: {df.shape[0]} dòng, {df.shape[1]} cột")

    # 1. Bỏ cột Unnamed nếu có
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    # 2. Trích xuất số từ các cột bị dính chữ
    print("Đang chuẩn hóa các cột số...")
    df['Diện tích']    = df['Diện tích'].apply(lay_so)
    df['Số tầng']      = df['Số tầng'].apply(lay_so)
    df['Dài']          = df['Dài'].apply(lay_so)
    df['Rộng']         = df['Rộng'].apply(lay_so)
    df['Số phòng ngủ'] = df['Số phòng ngủ'].apply(lay_so)

    # 3. Quy đổi đơn vị giá/m2 và tính tổng giá
    print("Đang quy đổi đơn vị giá...")
    df['Gia_m2_trieu'] = df['Giá/m2'].apply(parse_gia_per_m2)
    df['Tong_gia_ty'] = df['Gia_m2_trieu'] * df['Diện tích'] / 1000

    # 4. Xử lý dữ liệu thiếu
    print("Đang xử lý dữ liệu khuyết thiếu...")
    df = df.drop(columns=['Dài', 'Rộng', 'Số tầng'])
    df['Giấy tờ pháp lý'] = df['Giấy tờ pháp lý'].fillna('Không rõ')
    df['Số phòng ngủ'] = df['Số phòng ngủ'].fillna(df['Số phòng ngủ'].median())
    df = df.dropna(subset=['Tong_gia_ty', 'Diện tích', 'Quận', 'Loại hình nhà ở'])

    # 5. Lọc bỏ Outliers
    print("\nLỰA CHỌN PHƯƠNG ÁN LỌC OUTLIERS:")
    print(" 1. IQR Strict (hệ số 1.5) - Cấu hình cũ (Max Diện tích = 74m², Max Giá = 7.45 tỷ)")
    print(" 2. IQR Relaxed (hệ số 3.0) - Bản nới lỏng (Max Diện tích = ~110m², Max Giá = ~14 tỷ)")
    print(" 3. Custom Realistic (Khuyên dùng) - Giữ lại nhà diện tích từ 10m² đến 300m², tổng giá từ 100 triệu đến 50 tỷ VNĐ")
    
    # Mặc định sử dụng phương án 3 (Custom Realistic) để mô hình có thể dự báo các nhà diện tích lớn thực tế
    choice = "3"
    if len(sys.argv) > 1:
        if sys.argv[1] in ['1', '2', '3']:
            choice = sys.argv[1]
    
    print(f"--> Phương án được chọn: Phương án {choice}")

    so_dong_truoc = df.shape[0]

    if choice == "1":
        df = apply_iqr(df, 'Diện tích', he_so=1.5)
        df = apply_iqr(df, 'Tong_gia_ty', he_so=1.5)
        df = apply_iqr(df, 'Gia_m2_trieu', he_so=1.5)
    elif choice == "2":
        df = apply_iqr(df, 'Diện tích', he_so=3.0)
        df = apply_iqr(df, 'Tong_gia_ty', he_so=3.0)
        df = apply_iqr(df, 'Gia_m2_trieu', he_so=3.0)
    else:
        # Custom Realistic: Giữ lại dữ liệu thực tế rộng hơn
        area_min, area_max = 10.0, 300.0
        price_min, price_max = 0.1, 50.0  # 100 triệu đến 50 tỷ
        unit_price_min, unit_price_max = 10.0, 600.0  # 10 triệu đến 600 triệu/m2
        
        print(f" - [Diện tích] Giữ lại khoảng: {area_min} -> {area_max} m²")
        print(f" - [Tổng giá] Giữ lại khoảng: {price_min} -> {price_max} tỷ VNĐ")
        print(f" - [Đơn giá/m²] Giữ lại khoảng: {unit_price_min} -> {unit_price_max} triệu/m²")
        
        df = df[
            (df['Diện tích'] >= area_min) & (df['Diện tích'] <= area_max) &
            (df['Tong_gia_ty'] >= price_min) & (df['Tong_gia_ty'] <= price_max) &
            (df['Gia_m2_trieu'] >= unit_price_min) & (df['Gia_m2_trieu'] <= unit_price_max)
        ]

    so_dong_sau = df.shape[0]
    print(f"Số dòng trước lọc outlier: {so_dong_truoc}")
    print(f"Số dòng sau lọc outlier:   {so_dong_sau}")
    print(f"Đã loại bỏ: {so_dong_truoc - so_dong_sau} dòng ({(so_dong_truoc - so_dong_sau)/so_dong_truoc*100:.2f}%)")

    # 6. Chọn cột mô hình, loại trùng và One-hot encoding
    print("\nĐang chuẩn bị dữ liệu mô hình và loại bỏ dòng trùng...")
    cot_bo = ['Ngày', 'Địa chỉ', 'Huyện', 'Giá/m2', 'Gia_m2_trieu']
    df_model = df.drop(columns=cot_bo).copy()

    duplicate_count = df_model.duplicated().sum()
    print(f"Số dòng trùng lặp theo bộ đặc trưng mô hình: {duplicate_count} dòng")
    if duplicate_count > 0:
        df_model = df_model.drop_duplicates().reset_index(drop=True)
        print(f"Kích thước sau khi loại trùng: {df_model.shape[0]} dòng, {df_model.shape[1]} cột")

    print("\nĐang thực hiện One-Hot Encoding...")
    cot_chu = ['Quận', 'Loại hình nhà ở', 'Giấy tờ pháp lý']
    df_encoded = pd.get_dummies(df_model, columns=cot_chu, drop_first=True)
    df_encoded = df_encoded.astype({c: int for c in df_encoded.columns if df_encoded[c].dtype == bool})

    # 7. Lưu file kết quả
    df_encoded.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"--> Đã lưu bộ dữ liệu sạch mới thành công vào: {CLEAN_DATA_PATH}")
    print(f"Kích thước bộ dữ liệu mới: {df_encoded.shape[0]} dòng, {df_encoded.shape[1]} cột")
    print(f"Giá trị Diện tích lớn nhất: {df_encoded['Diện tích'].max()} m²")
    print(f"Giá trị Tổng giá lớn nhất: {df_encoded['Tong_gia_ty'].max()} tỷ VNĐ")

if __name__ == "__main__":
    main()
