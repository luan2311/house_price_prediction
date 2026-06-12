import os
import json
import pickle
import sys
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, GradientBoostingRegressor

# Thiết lập chế độ chạy dòng lệnh hiển thị tiếng Việt và tắt cảnh báo
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

# Import các cấu hình và mô-đun dùng chung từ thư mục src/
from src.config import DATA_PATH, OUTPUT_DIR, TARGET_COL, NUM_COLS, RANDOM_STATE, SEEDS
from src.feature_engineering import perform_advanced_feature_engineering
from src.tuning import (
    tune_hyperparameters,
    LIGHTGBM_AVAILABLE,
    XGBOOST_AVAILABLE,
    CATBOOST_AVAILABLE
)
from src.model_pipelines import (
    compare_target_transformations,
    train_all_pipelines
)
from src.evaluation import (
    calculate_extended_metrics,
    analyze_stability,
    perform_error_analysis,
    generate_all_plots,
    save_feature_importance,
    plot_base_model_metrics,
    plot_base_model_r2_comparison
)

# Đảm bảo thư mục Output tồn tại
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=========================================================")
print(" PHẦN 1: ĐỌC DỮ LIỆU SẠCH VÀ CHỐNG LEAKAGE")
print("=========================================================")

if not os.path.exists(DATA_PATH):
    # Fallback nếu không có trong Datasets
    DATA_PATH = 'data_clean.csv'

if not os.path.exists(DATA_PATH):
    print(f"LỖI: Không tìm thấy file dữ liệu tại '{DATA_PATH}'!")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
print(f"Dữ liệu ban đầu: {df.shape[0]} dòng, {df.shape[1]} cột")

# Loại bỏ các dòng trùng lặp trước khi phân chia tập train/val/test
duplicate_count = df.duplicated().sum()
print(f"Số lượng dòng trùng lặp phát hiện: {duplicate_count} dòng")
if duplicate_count > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Đã loại bỏ trùng lặp. Dữ liệu độc nhất: {df.shape[0]} dòng")

print("\n=========================================================")
print(" PHẦN 2: FEATURE ENGINEERING BỔ SUNG")
print("=========================================================")

df_engineered = perform_advanced_feature_engineering(df)
print(f"Tổng số đặc trưng sau Feature Engineering: {df_engineered.shape[1] - 1}")

# Phân chia dữ liệu Train (75%) / Validation (10%) / Test (15%)
X = df_engineered.drop(columns=[TARGET_COL])
y = df_engineered[TARGET_COL]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=10/85, random_state=RANDOM_STATE
)

# Khởi tạo bộ tiền xử lý chỉ scale các cột số liên tục
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), NUM_COLS)
    ],
    remainder='passthrough'
)

print("\n=========================================================")
print(" PHẦN 3: SO SÁNH TARGET TRANSFORMATION CHI TIẾT")
print("=========================================================")

base_models = {
    'Hist Gradient Boosting': HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    'Random Forest': RandomForestRegressor(n_estimators=30, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1),
    'Gradient Boosting (sklearn)': GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=RANDOM_STATE)
}

if LIGHTGBM_AVAILABLE:
    from lightgbm import LGBMRegressor
    base_models['LightGBM'] = LGBMRegressor(n_estimators=100, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)
if XGBOOST_AVAILABLE:
    from xgboost import XGBRegressor
    base_models['XGBoost'] = XGBRegressor(n_estimators=100, max_depth=6, random_state=RANDOM_STATE, n_jobs=-1)
if CATBOOST_AVAILABLE:
    from catboost import CatBoostRegressor
    base_models['CatBoost'] = CatBoostRegressor(iterations=150, depth=6, random_state=RANDOM_STATE, verbose=0, thread_count=-1)

target_results_df, best_target_mode, val_absolute_errors = compare_target_transformations(
    base_models, preprocessor, X_train, y_train, X_val, y_val
)

validation_comparison_path = os.path.join(OUTPUT_DIR, 'validation_comparison.csv')
target_results_df.to_csv(validation_comparison_path, index=False)
print(f"Đã lưu bảng so sánh Target vào {validation_comparison_path}")

# Vẽ các biểu đồ cột đứng so sánh 4 chỉ số chính của mô hình cơ sở
plot_base_model_metrics(target_results_df, best_target_mode, OUTPUT_DIR)

# Vẽ biểu đồ cột đôi so sánh R2 và Adjusted R2 của các mô hình cơ sở
plot_base_model_r2_comparison(target_results_df, best_target_mode, OUTPUT_DIR)

print("\n=========================================================")
print(" PHẦN 4: HYPERPARAMETER TUNING BẰNG OPTUNA")
print("=========================================================")

tuning_models = ['Hist Gradient Boosting']
if LIGHTGBM_AVAILABLE: tuning_models.append('LightGBM')
if XGBOOST_AVAILABLE: tuning_models.append('XGBoost')
if CATBOOST_AVAILABLE: tuning_models.append('CatBoost')

tuned_params_mae, tuned_params_rmse = tune_hyperparameters(
    X_train, y_train, X_val, y_val, preprocessor, best_target_mode, tuning_models, random_state=RANDOM_STATE
)

print("\n=========================================================")
print(" PHẦN 5: XÂY DỰNG CÁC PIPELINE NÂNG CAO")
print("=========================================================")

results = train_all_pipelines(
    X_train, y_train, X_val, y_val, X_train_val, y_train_val, X_test, y_test,
    preprocessor, NUM_COLS, tuned_params_mae, tuned_params_rmse, best_target_mode, base_models, random_state=RANDOM_STATE
)

pipeline_comparison_df = results['comparison_df']
pipeline_comparison_df.to_csv(os.path.join(OUTPUT_DIR, 'model_metrics.csv'), index=False)

print("\nBẢNG SO SÁNH HIỆU NĂNG CÁC PIPELINE TRÊN TEST SET:")
print(pipeline_comparison_df[['Pipeline', 'R2', 'MAE', 'RMSE', 'MAPE (%)', 'MedAE', 'Mean Bias', 'Median Residual']].to_string(index=False))

best_r2_pipe_name = results['best_r2_pipe_name']
best_r2_pipe_row = results['best_r2_pipe_row']
print(f"\n=> [best_r2_rmse] Mô hình tối ưu phương sai: {best_r2_pipe_name} (R2: {best_r2_pipe_row['R2']:.4f}, RMSE: {best_r2_pipe_row['RMSE']:.4f})")

best_mae_pipe_name = results['best_mae_pipe_name']
best_mae_pipe_row = results['best_mae_pipe_row']
best_mae_pkg = results['mae_pkg']
best_overall_name = best_mae_pkg['model_name']
best_overall_target = best_mae_pkg.get('target_mode', 'original')
print(f"=> [best_mae_mape] Mô hình tối ưu thực tế cho demo: {best_mae_pipe_name} (MAE: {best_mae_pipe_row['MAE']:.4f}, MAPE: {best_mae_pipe_row['MAPE (%)']:.2f}%)")

# Ghi file best_model.pkl
best_model_save_path = os.path.join(OUTPUT_DIR, 'best_model.pkl')
with open(best_model_save_path, 'wb') as f:
    pickle.dump({
        'features': list(X.columns),
        'best_mae_mape': best_mae_pkg,
        'best_r2_rmse': results['r2_pkg']
    }, f)
print(f"\nĐã lưu mô hình tối ưu cho cả 2 mục tiêu vào: {best_model_save_path}")

# Ghi best_model_info.json
best_model_info_path = os.path.join(OUTPUT_DIR, 'best_model_info.json')
model_info = {
    'best_r2_rmse_pipeline': best_r2_pipe_name,
    'best_r2_rmse_metrics': {
        'R2': float(best_r2_pipe_row['R2']),
        'MAE': float(best_r2_pipe_row['MAE']),
        'RMSE': float(best_r2_pipe_row['RMSE']),
        'MAPE': float(best_r2_pipe_row['MAPE (%)'])
    },
    'best_mae_mape_pipeline': best_mae_pipe_name,
    'best_mae_mape_metrics': {
        'R2': float(best_mae_pipe_row['R2']),
        'MAE': float(best_mae_pipe_row['MAE']),
        'RMSE': float(best_mae_pipe_row['RMSE']),
        'MAPE': float(best_mae_pipe_row['MAPE (%)'])
    }
}
with open(best_model_info_path, 'w', encoding='utf-8') as f:
    json.dump(model_info, f, ensure_ascii=False, indent=4)
print(f"Đã lưu siêu dữ liệu JSON vào: {best_model_info_path}")

# Phần 6: Phân tích độ ổn định
base_mae_estimator_name = results['best_base_mae_model_name']
base_mae_estimator = base_models[base_mae_estimator_name]
target_mode_mae = results['target_mode_mae']
analyze_stability(X, y, preprocessor, base_mae_estimator, target_mode_mae, SEEDS, OUTPUT_DIR)

# Phần 7: Thống kê lỗi chi tiết
chosen_predictions = results['final_predictions_test'][
    'Base MAE' if best_mae_pipe_name == 'Base (Best MAE/MAPE)' else
    'Base R2' if best_mae_pipe_name == 'Base (Best R2/RMSE)' else
    'Unit Price' if best_mae_pipe_name == 'Unit Price Predictor' else
    'Residual Corrected' if best_mae_pipe_name == 'Residual Corrected Model' else
    'Segmented' if best_mae_pipe_name == 'Segmented Predictor' else 'Stacking'
]
residuals_final = y_test - chosen_predictions

error_price_df, error_dist_df, error_area_df, test_price_cats, test_districts, test_area_cats, price_order = perform_error_analysis(
    y_test, chosen_predictions, X_test, OUTPUT_DIR
)

# Ghi file test_result.txt
test_result_path = os.path.join(OUTPUT_DIR, 'test_result.txt')
with open(test_result_path, 'w', encoding='utf-8') as f:
    f.write("=== PHÂN TÍCH ĐÁNH GIÁ MÔ HÌNH DỰ BÁO GIÁ NHÀ HÀ NỘI ===\n\n")
    f.write(f"Mô hình được tối ưu và chọn làm chính thức (MAE): {best_mae_pipe_name} ({best_overall_name})\n")
    f.write(f"Chế độ xử lý target: {best_overall_target}\n\n")
    f.write("CHỈ SỐ TRÊN TEST SET:\n")
    f.write(f" - R2 Score: {best_mae_pipe_row['R2']:.5f}\n")
    f.write(f" - MAE: {best_mae_pipe_row['MAE']:.5f} tỷ đồng\n")
    f.write(f" - RMSE: {best_mae_pipe_row['RMSE']:.5f} tỷ đồng\n")
    f.write(f" - MAPE: {best_mae_pipe_row['MAPE (%)']:.4f}%\n")
    f.write(f" - MedAE: {best_mae_pipe_row['MedAE']:.5f} tỷ đồng\n")
    f.write(f" - Mean Bias: {best_mae_pipe_row['Mean Bias']:.5f} tỷ đồng\n")
    f.write(f" - Median Residual: {best_mae_pipe_row['Median Residual']:.5f} tỷ đồng\n\n")
    f.write("=== PHÂN TÍCH THEO PHÂN KHÚC GIÁ ===\n")
    f.write(error_price_df.to_string(index=False))
print(f"Đã ghi kết quả văn bản chi tiết vào: {test_result_path}")

# Phần 8: Vẽ các biểu đồ
generate_all_plots(
    y_test, chosen_predictions, residuals_final, X_test['Diện tích'], val_absolute_errors,
    test_price_cats, test_districts, test_area_cats, price_order, OUTPUT_DIR
)

# Phần 9: Feature Importance
save_feature_importance(best_mae_pkg, X, OUTPUT_DIR)

print("\nHOÀN THÀNH QUÁ TRÌNH TỐI ƯU HÓA VÀ ĐÁNH GIÁ MÔ HÌNH NÂNG CAO!")
