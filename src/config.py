import os

# Cấu hình đường dẫn và tham số chung cho dự án
DATA_PATH = os.path.join('Datasets', 'data_clean.csv')
OUTPUT_DIR = 'Output'
TARGET_COL = 'Tong_gia_ty'
RANDOM_STATE = 42
SEEDS = [21, 42, 2024, 2025, 2311]

# Các đặc trưng số liên tục cần chuẩn hóa
NUM_COLS = ['Diện tích', 'Số phòng ngủ', 'Dien_tich_moi_phong', 'log_dien_tich', 'sqrt_dien_tich']
