import os
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, PredefinedSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.base import clone

# Hỗ trợ hiển thị tiếng Việt trong console Windows
sys.stdout.reconfigure(encoding='utf-8')

# Đảm bảo tồn tại thư mục Output
output_dir = 'Output'
os.makedirs(output_dir, exist_ok=True)

print("=========================================================")
print(" PHẦN 1: ĐỌC DỮ LIỆU VÀ TIỀN XỬ LÝ TRÁNH DATA LEAKAGE")
print("=========================================================")

# Tìm file dữ liệu sạch
data_path = os.path.join(output_dir, 'data_clean.csv')
if not os.path.exists(data_path):
    data_path = 'data_clean.csv'

if not os.path.exists(data_path):
    print(f"LỖI: Không tìm thấy file dữ liệu tại '{data_path}'!")
    sys.exit(1)

df = pd.read_csv(data_path)
print(f"Dữ liệu ban đầu: {df.shape[0]} dòng, {df.shape[1]} cột")

# Kiểm tra dữ liệu thiếu
missing_count = df.isna().sum().sum()
print(f"Số lượng ô dữ liệu thiếu (missing values): {missing_count}")

# Xử lý các dòng trùng lặp (duplicates) TRƯỚC KHI CHIA dữ liệu
duplicate_count = df.duplicated().sum()
print(f"Số lượng dòng trùng lặp phát hiện: {duplicate_count} dòng")
if duplicate_count > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Đã loại bỏ trùng lặp. Kích thước dữ liệu mới: {df.shape[0]} dòng, {df.shape[1]} cột")

# Tách biến mục tiêu
target_col = 'Tong_gia_ty'
if target_col not in df.columns:
    print(f"LỖI: Cột target '{target_col}' không tồn tại trong dữ liệu!")
    sys.exit(1)

print("\n=========================================================")
print(" PHẦN 2: FEATURE ENGINEERING (THIẾT KẾ ĐẶC TRƯNG MỚI)")
print("=========================================================")

def perform_feature_engineering(data):
    """
    Tạo các đặc trưng mới như yêu cầu mà không gây leakage từ target
    """
    df_feat = data.copy()
    
    # 1. Dien_tich_moi_phong (Tránh chia cho 0)
    beds_safe = df_feat['Số phòng ngủ'].replace(0, 1)
    df_feat['Dien_tich_moi_phong'] = df_feat['Diện tích'] / beds_safe
    
    # 2. Nhóm diện tích (nhỏ < 35m2, trung bình 35-50m2, lớn > 50m2)
    df_feat['Nhóm diện tích_nhỏ'] = (df_feat['Diện tích'] < 35).astype(int)
    df_feat['Nhóm diện tích_trung bình'] = ((df_feat['Diện tích'] >= 35) & (df_feat['Diện tích'] <= 50)).astype(int)
    df_feat['Nhóm diện tích_lớn'] = (df_feat['Diện tích'] > 50).astype(int)
    
    # 3. Nhóm số phòng ngủ (nhỏ <= 2 phòng, trung bình 3-4 phòng, lớn >= 5 phòng)
    df_feat['Nhóm phòng ngủ_nhỏ'] = (df_feat['Số phòng ngủ'] <= 2).astype(int)
    df_feat['Nhóm phòng ngủ_trung bình'] = ((df_feat['Số phòng ngủ'] >= 3) & (df_feat['Số phòng ngủ'] <= 4)).astype(int)
    df_feat['Nhóm phòng ngủ_lớn'] = (df_feat['Số phòng ngủ'] >= 5).astype(int)
    
    # Xác định các cột phân loại đã one-hot
    district_cols = [c for c in df_feat.columns if c.startswith('Quận_')]
    type_cols = [c for c in df_feat.columns if c.startswith('Loại hình nhà ở_')]
    legal_cols = [c for c in df_feat.columns if c.startswith('Giấy tờ pháp lý_')]
    
    # 4. Tương tác Diện tích x Quận/Huyện
    for col in district_cols:
        df_feat[f"Diện tích x {col}"] = df_feat['Diện tích'] * df_feat[col]
        
    # 5. Tương tác Loại hình x Quận/Huyện
    for t_col in type_cols:
        for d_col in district_cols:
            df_feat[f"{t_col} x {d_col}"] = df_feat[t_col] * df_feat[d_col]
            
    # 6. Tương tác Pháp lý x Quận/Huyện
    for l_col in legal_cols:
        for d_col in district_cols:
            df_feat[f"{l_col} x {d_col}"] = df_feat[l_col] * df_feat[d_col]
            
    return df_feat

# Tạo đặc trưng mới cho toàn bộ dữ liệu
df_engineered = perform_feature_engineering(df)
print(f"Số lượng đặc trưng sau khi Feature Engineering: {df_engineered.shape[1] - 1}")

# Phân chia dữ liệu Train (75%) / Validation (10%) / Test (15%)
X = df_engineered.drop(columns=[target_col])
y = df_engineered[target_col]

# Chia Train+Val (85%) và Test (15%)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42
)
# Chia Train_Val thành Train (75% tổng) và Val (10% tổng)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=10/85, random_state=42
)

print(f"Tập huấn luyện (Train) : {X_train.shape[0]} dòng ({X_train.shape[0]/df_engineered.shape[0]*100:.1f}%)")
print(f"Tập kiểm định (Val)   : {X_val.shape[0]} dòng ({X_val.shape[0]/df_engineered.shape[0]*100:.1f}%)")
print(f"Tập kiểm thử (Test)    : {X_test.shape[0]} dòng ({X_test.shape[0]/df_engineered.shape[0]*100:.1f}%)")

# Thiết lập bộ tiền xử lý (scale 3 biến số liên tục gốc và phái sinh)
num_cols = ['Diện tích', 'Số phòng ngủ', 'Dien_tich_moi_phong']
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols)
    ],
    remainder='passthrough'
)

print("\n=========================================================")
print(" PHẦN 3: KIỂM TRA CÁC MÔ HÌNH NÂNG CAO")
print("=========================================================")

# Kiểm tra thư viện nâng cao
CATBOOST_AVAILABLE = False
LIGHTGBM_AVAILABLE = False
XGBOOST_AVAILABLE = False

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
    print("✓ Đã tìm thấy thư viện CatBoost")
except ImportError:
    print("✗ Không có thư viện CatBoost. Sẽ bỏ qua.")

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
    print("✓ Đã tìm thấy thư viện LightGBM")
except ImportError:
    print("✗ Không có thư viện LightGBM. Sẽ bỏ qua.")

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
    print("✓ Đã tìm thấy thư viện XGBoost")
except ImportError:
    print("✗ Không có thư viện XGBoost. Sẽ bỏ qua.")

# Định nghĩa các mô hình cơ bản và nâng cao sẽ thử nghiệm
base_models = {
    'Hist Gradient Boosting': HistGradientBoostingRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1),
    'Extra Trees': ExtraTreesRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1),
    'Gradient Boosting (sklearn)': GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42)
}

if LIGHTGBM_AVAILABLE:
    base_models['LightGBM'] = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)
if XGBOOST_AVAILABLE:
    base_models['XGBoost'] = XGBRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
if CATBOOST_AVAILABLE:
    base_models['CatBoost'] = CatBoostRegressor(iterations=200, depth=6, random_state=42, verbose=0, thread_count=-1)

# Hàm tính toán các chỉ số đánh giá
def calculate_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 0.01, None))) * 100
    medae = median_absolute_error(y_true, y_pred)
    return {
        'R2': r2,
        'MAE': mae,
        'RMSE': rmse,
        'MAPE (%)': mape,
        'MedAE': medae
    }

print("\n=========================================================")
print(" PHẦN 4: THỬ NGHIỆM TARGET TRANSFORMATION VỚI MAE")
print("=========================================================")

target_comparison = []
best_target_mode = {}  # Lưu trữ phương án tốt nhất cho mỗi mô hình

for name, model in base_models.items():
    print(f"\n--- Đánh giá mô hình {name} ---")
    
    # 1. Huấn luyện với Target gốc
    pipeline_orig = Pipeline([('preprocessor', preprocessor), ('regressor', model)])
    pipeline_orig.fit(X_train, y_train)
    y_pred_val_orig = pipeline_orig.predict(X_val)
    metrics_orig = calculate_metrics(y_val, y_pred_val_orig)
    
    # 2. Huấn luyện với Log-Transform target: log1p
    y_train_log = np.log1p(y_train)
    pipeline_log = Pipeline([('preprocessor', preprocessor), ('regressor', model)])
    pipeline_log.fit(X_train, y_train_log)
    y_pred_val_log_raw = pipeline_log.predict(X_val)
    y_pred_val_log = np.expm1(y_pred_val_log_raw)
    metrics_log = calculate_metrics(y_val, y_pred_val_log)
    
    print(f" [Target Gốc] R2: {metrics_orig['R2']:.4f} | MAE: {metrics_orig['MAE']:.4f} | MAPE: {metrics_orig['MAPE (%)']:.2f}%")
    print(f" [Log Target ] R2: {metrics_log['R2']:.4f} | MAE: {metrics_log['MAE']:.4f} | MAPE: {metrics_log['MAPE (%)']:.2f}%")
    
    target_comparison.append({
        'Model': name,
        'Orig_R2': metrics_orig['R2'],
        'Orig_MAE': metrics_orig['MAE'],
        'Orig_RMSE': metrics_orig['RMSE'],
        'Orig_MAPE (%)': metrics_orig['MAPE (%)'],
        'Log_R2': metrics_log['R2'],
        'Log_MAE': metrics_log['MAE'],
        'Log_RMSE': metrics_log['RMSE'],
        'Log_MAPE (%)': metrics_log['MAPE (%)'],
    })
    
    # Lựa chọn target tốt nhất dựa trên MAE (MAE càng thấp càng tốt)
    if metrics_log['MAE'] <= metrics_orig['MAE']:
        best_target_mode[name] = 'log'
        print(f" => Lựa chọn tốt nhất cho {name}: Log-Transform Target (MAE: {metrics_log['MAE']:.4f})")
    else:
        best_target_mode[name] = 'original'
        print(f" => Lựa chọn tốt nhất cho {name}: Target Gốc (MAE: {metrics_orig['MAE']:.4f})")

# Lưu bảng so sánh Target
comparison_df = pd.DataFrame(target_comparison)
comparison_df.to_csv(os.path.join(output_dir, 'validation_comparison.csv'), index=False)

print("\n=========================================================")
print(" PHẦN 5: HYPERPARAMETER TUNING (TINH CHỈNH SIÊU THAM SỐ KHÔNG LEAKAGE)")
print("=========================================================")

# Thiết lập PredefinedSplit để tune trên tập Validation
split_index = [-1] * len(X_train) + [0] * len(X_val)
pds = PredefinedSplit(test_fold=split_index)
X_train_val = pd.concat([X_train, X_val]).reset_index(drop=True)
y_train_val = pd.concat([y_train, y_val]).reset_index(drop=True)

# Khai báo không gian tham số cho các mô hình
param_dists = {}

# 1. HistGradientBoosting
param_dists['Hist Gradient Boosting'] = {
    'regressor__max_iter': [100, 200, 300],
    'regressor__learning_rate': [0.01, 0.05, 0.1, 0.2],
    'regressor__max_leaf_nodes': [31, 63, 127],
    'regressor__max_depth': [6, 10, 15, None],
    'regressor__min_samples_leaf': [10, 20, 50],
    'regressor__l2_regularization': [0.0, 0.1, 1.0, 10.0]
}

# 2. Random Forest
param_dists['Random Forest'] = {
    'regressor__n_estimators': [50, 100],
    'regressor__max_depth': [10, 15, 20],
    'regressor__min_samples_leaf': [2, 5, 10],
    'regressor__max_features': ['sqrt', 'log2', None]
}

# 3. Extra Trees
param_dists['Extra Trees'] = {
    'regressor__n_estimators': [50, 100],
    'regressor__max_depth': [10, 15, 20],
    'regressor__min_samples_leaf': [2, 5, 10],
    'regressor__max_features': ['sqrt', 'log2', None]
}

# 4. Gradient Boosting sklearn
param_dists['Gradient Boosting (sklearn)'] = {
    'regressor__n_estimators': [100, 200],
    'regressor__learning_rate': [0.05, 0.1],
    'regressor__max_depth': [4, 6, 8],
    'regressor__min_samples_leaf': [5, 10, 20]
}

# 5. LightGBM
if LIGHTGBM_AVAILABLE:
    param_dists['LightGBM'] = {
        'regressor__n_estimators': [100, 200, 300],
        'regressor__learning_rate': [0.01, 0.05, 0.1],
        'regressor__max_depth': [6, 10, 15, -1],
        'regressor__num_leaves': [31, 63, 127],
        'regressor__reg_alpha': [0.0, 0.1, 1.0],
        'regressor__reg_lambda': [0.0, 0.1, 1.0, 10.0],
        'regressor__subsample': [0.8, 1.0],
        'regressor__colsample_bytree': [0.8, 1.0]
    }

# 6. XGBoost
if XGBOOST_AVAILABLE:
    param_dists['XGBoost'] = {
        'regressor__n_estimators': [100, 200, 300],
        'regressor__learning_rate': [0.01, 0.05, 0.1],
        'regressor__max_depth': [4, 6, 8],
        'regressor__reg_alpha': [0.0, 0.1, 1.0],
        'regressor__reg_lambda': [0.0, 0.1, 1.0, 10.0],
        'regressor__subsample': [0.8, 1.0],
        'regressor__colsample_bytree': [0.8, 1.0]
    }

# 7. CatBoost
if CATBOOST_AVAILABLE:
    param_dists['CatBoost'] = {
        'regressor__iterations': [100, 200, 300],
        'regressor__learning_rate': [0.01, 0.05, 0.1],
        'regressor__depth': [4, 6, 8],
        'regressor__l2_leaf_reg': [1.0, 3.0, 5.0, 10.0],
        'regressor__subsample': [0.8, 1.0]
    }

final_pipelines = {}
val_metrics_list = []
test_metrics_list = []
val_absolute_errors = {}

for name, model in base_models.items():
    print(f"\n--- Đang tinh chỉnh siêu tham số cho: {name} ---")
    
    # Thiết lập pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])
    
    # Target tương ứng tốt nhất
    target_mode = best_target_mode[name]
    if target_mode == 'log':
        y_train_val_tuned = np.log1p(y_train_val)
    else:
        y_train_val_tuned = y_train_val
        
    # Randomized Search
    rs = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dists[name],
        n_iter=5,
        cv=pds,
        scoring='neg_mean_absolute_error',
        random_state=42,
        n_jobs=-1
    )
    
    rs.fit(X_train_val, y_train_val_tuned)
    best_params = rs.best_params_
    print(f" Tham số tối ưu tìm được: {best_params}")
    
    # Cấu hình lại mô hình với tham số tối ưu
    # Xóa tiền tố 'regressor__' từ tham số để truyền trực tiếp vào estimator
    cleaned_params = {k.replace('regressor__', ''): v for k, v in best_params.items()}
    
    # Tạo clone để tránh lỗi "You can't change params of fitted model" đối với CatBoost
    fresh_model_val = clone(model)
    fresh_model_val.set_params(**cleaned_params)
    
    # 1. Khởi tạo pipeline đánh giá không bị leakage trên Val (chỉ train trên X_train)
    pipeline_val = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', fresh_model_val)
    ])
    
    if target_mode == 'log':
        pipeline_val.fit(X_train, np.log1p(y_train))
        y_pred_val_unbiased = np.expm1(pipeline_val.predict(X_val))
    else:
        pipeline_val.fit(X_train, y_train)
        y_pred_val_unbiased = pipeline_val.predict(X_val)
        
    # Tính toán các chỉ số Val không bị leakage
    metrics_val = calculate_metrics(y_val, y_pred_val_unbiased)
    metrics_val['Model'] = name
    metrics_val['Target Mode'] = target_mode
    val_metrics_list.append(metrics_val)
    val_absolute_errors[name] = np.abs(y_val - y_pred_val_unbiased)
    
    # Tạo clone mới để huấn luyện trên toàn bộ Train + Val
    fresh_model_final = clone(model)
    fresh_model_final.set_params(**cleaned_params)
    
    # 2. Khởi tạo pipeline huấn luyện lại trên toàn bộ Train + Val để đánh giá Test
    pipeline_final = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', fresh_model_final)
    ])
    
    if target_mode == 'log':
        pipeline_final.fit(X_train_val, np.log1p(y_train_val))
        y_pred_test_raw = pipeline_final.predict(X_test)
        y_pred_test = np.expm1(y_pred_test_raw)
    else:
        pipeline_final.fit(X_train_val, y_train_val)
        y_pred_test_raw = pipeline_final.predict(X_test)
        y_pred_test = y_pred_test_raw
        
    # Tính toán các chỉ số trên Test Set
    metrics_test = calculate_metrics(y_test, y_pred_test)
    metrics_test['Model'] = name
    metrics_test['Target Mode'] = target_mode
    test_metrics_list.append(metrics_test)
    
    # Lưu lại pipeline cuối cùng đã huấn luyện trên Train + Val
    final_pipelines[name] = pipeline_final

# Chuyển bảng kết quả sang DataFrame
val_results_df = pd.DataFrame(val_metrics_list)
test_results_df = pd.DataFrame(test_metrics_list)

print("\nKẾT QUẢ ĐÁNH GIÁ MÔ HÌNH ĐÃ TINH CHỈNH TRÊN TẬP VALIDATION (KHÔNG LEAKAGE):")
print(val_results_df[['Model', 'Target Mode', 'R2', 'MAE', 'RMSE', 'MAPE (%)', 'MedAE']].to_string(index=False))

print("\nKẾT QUẢ ĐÁNH GIÁ MÔ HÌNH ĐÃ TINH CHỈNH TRÊN TẬP TEST:")
print(test_results_df[['Model', 'Target Mode', 'R2', 'MAE', 'RMSE', 'MAPE (%)', 'MedAE']].to_string(index=False))

# Lựa chọn mô hình tốt nhất dựa trên Validation R2 (hoặc MAE) không bị leakage
best_overall_model_name = val_results_df.sort_values(by='R2', ascending=False).iloc[0]['Model']
best_overall_target_mode = best_target_mode[best_overall_model_name]
best_overall_pipeline = final_pipelines[best_overall_model_name]

print(f"\n=> MÔ HÌNH TỐT NHẤT CHỌN DỰA TRÊN VALIDATION: {best_overall_model_name} (Target: {best_overall_target_mode})")

# Lưu mô hình tốt nhất vào pickle
best_model_save_path = os.path.join(output_dir, 'best_model.pkl')
with open(best_model_save_path, 'wb') as f:
    pickle.dump({
        'pipeline': best_overall_pipeline,
        'features': list(X.columns),
        'model_name': best_overall_model_name,
        'target_mode': best_overall_target_mode
    }, f)
print(f"Đã lưu mô hình tốt nhất vào: {best_model_save_path}")

# Lưu các bảng kết quả so sánh
val_results_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'), index=False)

print("\n=========================================================")
print(" PHẦN 6: ĐÁNH GIÁ MÔ HÌNH CUỐI CÙNG TRÊN TẬP TEST")
print("=========================================================")

y_pred_final_raw = best_overall_pipeline.predict(X_test)
if best_overall_target_mode == 'log':
    y_pred_final = np.expm1(y_pred_final_raw)
else:
    y_pred_final = y_pred_final_raw

final_test_metrics = calculate_metrics(y_test, y_pred_final)

# Ghi file test_result.txt
test_result_path = os.path.join(output_dir, 'test_result.txt')
with open(test_result_path, 'w', encoding='utf-8') as f:
    f.write(f"=== KẾT QUẢ ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST ===\n")
    f.write(f"Mô hình được chọn: {best_overall_model_name}\n")
    f.write(f"Chế độ xử lý target: {best_overall_target_mode}\n")
    f.write(f"R2 Score: {final_test_metrics['R2']:.6f}\n")
    f.write(f"MAE: {final_test_metrics['MAE']:.6f} tỷ đồng\n")
    f.write(f"RMSE: {final_test_metrics['RMSE']:.6f} tỷ đồng\n")
    f.write(f"MAPE: {final_test_metrics['MAPE (%)']:.4f}%\n")
    f.write(f"MedAE: {final_test_metrics['MedAE']:.6f} tỷ đồng\n")
print(f"Đã ghi kết quả đánh giá tập Test vào: {test_result_path}")
for k, v in final_test_metrics.items():
    print(f" - {k:<10} : {v:.4f}")

print("\n=========================================================")
print(" PHẦN 7: VẼ CÁC BIỂU ĐỒ PHÂN TÍCH SAI SỐ (ERROR ANALYSIS)")
print("=========================================================")

sns.set_theme(style="whitegrid")

# 1. Boxplot so sánh sai số tuyệt đối trên tập Validation cho tất cả mô hình
plt.figure(figsize=(12, 6))
error_df = pd.DataFrame(val_absolute_errors)
sns.boxplot(data=error_df, orient='h', palette='Set2')
plt.title('So sánh phân phối sai số tuyệt đối của các mô hình (Validation Set - Không Leakage)', fontsize=14, fontweight='bold')
plt.xlabel('Sai số tuyệt đối (Tỷ đồng)', fontsize=12)
plt.ylabel('Mô hình', fontsize=12)
plt.tight_layout()
comp_boxplot_path = os.path.join(output_dir, 'model_comparison_boxplot.png')
plt.savefig(comp_boxplot_path, dpi=300)
plt.close()
print(f"Đã vẽ biểu đồ so sánh mô hình: {comp_boxplot_path}")

# 2. Tổ hợp biểu đồ evaluation_plots.png (Residual boxplot, Actual vs Predicted, Residual Histogram)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
residuals = y_test - y_pred_final

# a) Scatter plot Actual vs Predicted
sns.scatterplot(x=y_test, y=y_pred_final, alpha=0.4, color='#1f77b4', ax=axes[0, 0])
lims = [min(y_test.min(), y_pred_final.min()), max(y_test.max(), y_pred_final.max())]
axes[0, 0].plot(lims, lims, 'r--', alpha=0.75, zorder=3, label='Y_true = Y_pred')
axes[0, 0].set_title('So sánh Thực tế vs Dự đoán (Test Set)', fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Thực tế (Tỷ đồng)', fontsize=11)
axes[0, 0].set_ylabel('Dự đoán (Tỷ đồng)', fontsize=11)
axes[0, 0].legend()

# b) Residual boxplot
sns.boxplot(y=residuals, color='#ff7f0e', width=0.4, ax=axes[0, 1])
axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[0, 1].set_title('Phân phối Sai số Dự đoán (Residuals)', fontsize=13, fontweight='bold')
axes[0, 1].set_ylabel('Sai số (Thực tế - Dự đoán)', fontsize=11)

q1 = np.percentile(residuals, 25)
median = np.median(residuals)
q3 = np.percentile(residuals, 75)
axes[0, 1].text(0.1, median, f'Median: {median:.3f}', color='blue', fontweight='bold')
axes[0, 1].text(0.1, q1, f'Q1: {q1:.3f}', color='black')
axes[0, 1].text(0.1, q3, f'Q3: {q3:.3f}', color='black')

# c) Histogram residual
sns.histplot(residuals, kde=True, color='green', bins=50, ax=axes[1, 0])
axes[1, 0].axvline(0, color='red', linestyle='--', linewidth=1.5)
axes[1, 0].set_title('Phân phối Tần suất Sai số (Residual Histogram)', fontsize=13, fontweight='bold')
axes[1, 0].set_xlabel('Sai số (Thực tế - Dự đoán)', fontsize=11)
axes[1, 0].set_ylabel('Tần suất', fontsize=11)

# d) Sai số theo diện tích
sns.scatterplot(x=X_test['Diện tích'], y=residuals, alpha=0.3, color='purple', ax=axes[1, 1])
axes[1, 1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[1, 1].set_title('Sai số theo Diện tích', fontsize=13, fontweight='bold')
axes[1, 1].set_xlabel('Diện tích (m²)', fontsize=11)
axes[1, 1].set_ylabel('Sai số (Thực tế - Dự đoán)', fontsize=11)

plt.tight_layout()
eval_plots_path = os.path.join(output_dir, 'evaluation_plots.png')
plt.savefig(eval_plots_path, dpi=300)
plt.close()
print(f"Đã vẽ biểu đồ trực quan hóa: {eval_plots_path}")

# 3. Tổ hợp biểu đồ residual_analysis.png (Sai số theo khoảng giá & Sai số theo quận/huyện)
fig, axes = plt.subplots(2, 1, figsize=(14, 12))

# a) Sai số theo khoảng giá
q33 = np.percentile(y_test, 33.3)
q66 = np.percentile(y_test, 66.7)

def get_price_segment(price):
    if price < q33:
        return f'Giá thấp (< {q33:.2f} tỷ)'
    elif price <= q66:
        return f'Giá trung bình ({q33:.2f} - {q66:.2f} tỷ)'
    else:
        return f'Giá cao ({q66:.2f} tỷ +)'

price_segments = y_test.apply(get_price_segment)
order = [f'Giá thấp (< {q33:.2f} tỷ)', f'Giá trung bình ({q33:.2f} - {q66:.2f} tỷ)', f'Giá cao ({q66:.2f} tỷ +)']

sns.boxplot(x=price_segments, y=residuals, order=order, palette='Set3', ax=axes[0])
axes[0].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[0].set_title('Phân phối sai số theo khoảng giá bất động sản', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Phân khúc giá nhà', fontsize=11)
axes[0].set_ylabel('Sai số (Thực tế - Dự đoán) - Tỷ đồng', fontsize=11)

# b) Sai số theo quận/huyện
district_cols = [c for c in X_test.columns if c.startswith('Quận_')]
test_districts = X_test[district_cols].idxmax(axis=1).str.replace('Quận_', '')

# Nhóm các quận để vẽ boxplot không bị lỗi deprecation và trùng lặp
unique_districts = sorted(test_districts.unique())
sns.boxplot(x=test_districts, y=residuals, hue=test_districts, palette='coolwarm', legend=False, ax=axes[1])
axes[1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[1].set_title('Phân phối sai số dự đoán theo khu vực Quận/Huyện', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Quận/Huyện', fontsize=11)
axes[1].set_ylabel('Sai số (Thực tế - Dự đoán) - Tỷ đồng', fontsize=11)
axes[1].set_xticks(range(len(unique_districts)))
axes[1].set_xticklabels(unique_districts, rotation=45, ha='right')

plt.tight_layout()
resid_analysis_path = os.path.join(output_dir, 'residual_analysis.png')
plt.savefig(resid_analysis_path, dpi=300)
plt.close()
print(f"Đã vẽ phân tích sai số theo phân khúc/vùng: {resid_analysis_path}")

print("\n=========================================================")
print(" ĐÃ HOÀN THÀNH QUÁ TRÌNH HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH CẢI TIẾN!")
print("=========================================================")
