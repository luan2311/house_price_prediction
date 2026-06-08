import os
import json
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Tắt các cảnh báo không cần thiết
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, PredefinedSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.base import clone

# Hỗ trợ tiếng Việt trong terminal Windows
sys.stdout.reconfigure(encoding='utf-8')

# Kiểm tra thư viện nâng cao
CATBOOST_AVAILABLE = False
LIGHTGBM_AVAILABLE = False
XGBOOST_AVAILABLE = False
OPTUNA_AVAILABLE = False

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    pass

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    pass

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    pass

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    pass

# Đảm bảo tồn tại thư mục Output
output_dir = 'Output'
os.makedirs(output_dir, exist_ok=True)

print("=========================================================")
print(" PHẦN 1: ĐỌC DỮ LIỆU SẠCH VÀ CHỐNG LEAKAGE")
print("=========================================================")

data_path = os.path.join(output_dir, 'data_clean.csv')
if not os.path.exists(data_path):
    data_path = 'data_clean.csv'

if not os.path.exists(data_path):
    print(f"LỖI: Không tìm thấy file dữ liệu tại '{data_path}'!")
    sys.exit(1)

df = pd.read_csv(data_path)
print(f"Dữ liệu ban đầu: {df.shape[0]} dòng, {df.shape[1]} cột")

# Loại bỏ trùng lặp trước khi chia dữ liệu
duplicate_count = df.duplicated().sum()
print(f"Số lượng dòng trùng lặp phát hiện: {duplicate_count} dòng")
if duplicate_count > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Đã loại bỏ trùng lặp. Dữ liệu độc nhất: {df.shape[0]} dòng")

target_col = 'Tong_gia_ty'
if target_col not in df.columns:
    print(f"LỖI: Thiếu cột target '{target_col}'!")
    sys.exit(1)

print("\n=========================================================")
print(" PHẦN 2: FEATURE ENGINEERING BỔ SUNG")
print("=========================================================")

def perform_advanced_feature_engineering(data):
    df_feat = data.copy()
    
    # 1. Dien_tich_moi_phong
    df_feat['Dien_tich_moi_phong'] = df_feat['Diện tích'] / df_feat['Số phòng ngủ'].clip(lower=1)
    
    # 2. log_dien_tich & sqrt_dien_tich
    df_feat['log_dien_tich'] = np.log1p(df_feat['Diện tích'])
    df_feat['sqrt_dien_tich'] = np.sqrt(df_feat['Diện tích'])
    
    # 3. Nhóm diện tích nâng cao
    df_feat['Nhóm diện tích_<30'] = (df_feat['Diện tích'] < 30).astype(int)
    df_feat['Nhóm diện tích_30-40'] = ((df_feat['Diện tích'] >= 30) & (df_feat['Diện tích'] < 40)).astype(int)
    df_feat['Nhóm diện tích_40-50'] = ((df_feat['Diện tích'] >= 40) & (df_feat['Diện tích'] < 50)).astype(int)
    df_feat['Nhóm diện tích_50-70'] = ((df_feat['Diện tích'] >= 50) & (df_feat['Diện tích'] < 70)).astype(int)
    df_feat['Nhóm diện tích_>70'] = (df_feat['Diện tích'] >= 70).astype(int)
    
    # 4. Nhóm số phòng ngủ nâng cao
    df_feat['Nhóm phòng ngủ_1'] = (df_feat['Số phòng ngủ'] == 1).astype(int)
    df_feat['Nhóm phòng ngủ_2'] = (df_feat['Số phòng ngủ'] == 2).astype(int)
    df_feat['Nhóm phòng ngủ_3'] = (df_feat['Số phòng ngủ'] == 3).astype(int)
    df_feat['Nhóm phòng ngủ_4+'] = (df_feat['Số phòng ngủ'] >= 4).astype(int)
    
    # Xác định các cột phân loại đã one-hot
    district_cols = [c for c in df_feat.columns if c.startswith('Quận_') or c.startswith('Quận_Huyện ')]
    type_cols = [c for c in df_feat.columns if c.startswith('Loại hình nhà ở_')]
    legal_cols = [c for c in df_feat.columns if c.startswith('Giấy tờ pháp lý_')]
    
    # 5. Tương tác Diện tích x Quận/Huyện
    for col in district_cols:
        df_feat[f"Diện tích x {col}"] = df_feat['Diện tích'] * df_feat[col]
        df_feat[f"log_dien_tich x {col}"] = df_feat['log_dien_tich'] * df_feat[col]
        
    # 6. Tương tác Loại hình x Quận/Huyện
    for t_col in type_cols:
        for d_col in district_cols:
            df_feat[f"{t_col} x {d_col}"] = df_feat[t_col] * df_feat[d_col]
            
    # 7. Tương tác Pháp lý x Quận/Huyện
    for l_col in legal_cols:
        for d_col in district_cols:
            df_feat[f"{l_col} x {d_col}"] = df_feat[l_col] * df_feat[d_col]
            
    # 8. Tương tác Số phòng ngủ x Loại hình
    for t_col in type_cols:
        df_feat[f"Số phòng ngủ x {t_col}"] = df_feat['Số phòng ngủ'] * df_feat[t_col]
        
    return df_feat

# Lưu ý trong báo cáo: Dữ liệu hiện tại chưa có các trường: phường/xã, đường, số tầng, mặt tiền, độ rộng ngõ, tọa độ.
df_engineered = perform_advanced_feature_engineering(df)
print(f"Tổng số đặc trưng sau Feature Engineering: {df_engineered.shape[1] - 1}")

# Phân chia dữ liệu Train (75%) / Validation (10%) / Test (15%)
X = df_engineered.drop(columns=[target_col])
y = df_engineered[target_col]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=10/85, random_state=42
)

# Chỉ scale các cột số liên tục
num_cols = ['Diện tích', 'Số phòng ngủ', 'Dien_tich_moi_phong', 'log_dien_tich', 'sqrt_dien_tich']
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols)
    ],
    remainder='passthrough'
)

# Hàm tính toán chỉ số mở rộng
def calculate_extended_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 0.01, None))) * 100
    medae = median_absolute_error(y_true, y_pred)
    residuals = y_true - y_pred
    mean_bias = np.mean(residuals)
    median_residual = np.median(residuals)
    return {
        'R2': r2,
        'MAE': mae,
        'RMSE': rmse,
        'MAPE (%)': mape,
        'MedAE': medae,
        'Mean Bias': mean_bias,
        'Median Residual': median_residual
    }

print("\n=========================================================")
print(" PHẦN 3: SO SÁNH TARGET TRANSFORMATION CHI TIẾT")
print("=========================================================")

base_models = {
    'Hist Gradient Boosting': HistGradientBoostingRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=30, max_depth=12, random_state=42, n_jobs=-1),
    'Extra Trees': ExtraTreesRegressor(n_estimators=30, max_depth=12, random_state=42, n_jobs=-1),
    'Gradient Boosting (sklearn)': GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42)
}
if LIGHTGBM_AVAILABLE:
    base_models['LightGBM'] = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)
if XGBOOST_AVAILABLE:
    base_models['XGBoost'] = XGBRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
if CATBOOST_AVAILABLE:
    base_models['CatBoost'] = CatBoostRegressor(iterations=150, depth=6, random_state=42, verbose=0, thread_count=-1)

target_results = []
best_target_mode = {}
val_absolute_errors = {}

for name, model in base_models.items():
    # 1. Target gốc
    pipe_orig = Pipeline([('preprocessor', preprocessor), ('regressor', model)])
    pipe_orig.fit(X_train, y_train)
    pred_orig = pipe_orig.predict(X_val)
    m_orig = calculate_extended_metrics(y_val, pred_orig)
    
    # 2. Log-transform
    pipe_log = Pipeline([('preprocessor', preprocessor), ('regressor', model)])
    pipe_log.fit(X_train, np.log1p(y_train))
    pred_log = np.expm1(pipe_log.predict(X_val))
    m_log = calculate_extended_metrics(y_val, pred_log)
    
    target_results.append({
        'Model': name, 'Target': 'Original', 'R2': m_orig['R2'], 'MAE': m_orig['MAE'],
        'RMSE': m_orig['RMSE'], 'MAPE (%)': m_orig['MAPE (%)'], 'MedAE': m_orig['MedAE'],
        'Mean Bias': m_orig['Mean Bias'], 'Median Residual': m_orig['Median Residual']
    })
    target_results.append({
        'Model': name, 'Target': 'Log', 'R2': m_log['R2'], 'MAE': m_log['MAE'],
        'RMSE': m_log['RMSE'], 'MAPE (%)': m_log['MAPE (%)'], 'MedAE': m_log['MedAE'],
        'Mean Bias': m_log['Mean Bias'], 'Median Residual': m_log['Median Residual']
    })
    
    # Lưu chế độ target tốt nhất cho MAE
    if m_log['MAE'] <= m_orig['MAE']:
        best_target_mode[name] = 'log'
        val_absolute_errors[name] = np.abs(y_val - pred_log)
    else:
        best_target_mode[name] = 'original'
        val_absolute_errors[name] = np.abs(y_val - pred_orig)

validation_comparison_df = pd.DataFrame(target_results)
validation_comparison_df.to_csv(os.path.join(output_dir, 'validation_comparison.csv'), index=False)
print("Đã lưu bảng so sánh Target vào Output/validation_comparison.csv")

print("\n=========================================================")
print(" PHẦN 4: HYPERPARAMETER TUNING BẰNG OPTUNA")
print("=========================================================")

tuned_params_mae = {}
tuned_params_rmse = {}

# Đối với các mô hình chính, thực hiện tuning nhanh
tuning_models = ['Hist Gradient Boosting']
if LIGHTGBM_AVAILABLE: tuning_models.append('LightGBM')
if XGBOOST_AVAILABLE: tuning_models.append('XGBoost')
if CATBOOST_AVAILABLE: tuning_models.append('CatBoost')

split_index = [-1] * len(X_train) + [0] * len(X_val)
pds = PredefinedSplit(test_fold=split_index)
X_train_val = pd.concat([X_train, X_val]).reset_index(drop=True)
y_train_val = pd.concat([y_train, y_val]).reset_index(drop=True)

# Để tăng tốc, định nghĩa bộ tạo mô hình
def create_model_instance(name, params):
    if name == 'Hist Gradient Boosting':
        return HistGradientBoostingRegressor(random_state=42, **params)
    elif name == 'LightGBM':
        return LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1, **params)
    elif name == 'XGBoost':
        return XGBRegressor(random_state=42, n_jobs=-1, **params)
    elif name == 'CatBoost':
        return CatBoostRegressor(random_state=42, verbose=0, thread_count=-1, **params)
    return None

if OPTUNA_AVAILABLE:
    print("Bắt đầu tối ưu hóa bằng Optuna...")
    for name in tuning_models:
        target_mode = best_target_mode.get(name, 'log')
        y_train_tuned = np.log1p(y_train) if target_mode == 'log' else y_train
        y_val_tuned = np.log1p(y_val) if target_mode == 'log' else y_val
        
        # Tiền xử lý
        X_train_pre = preprocessor.fit_transform(X_train)
        X_val_pre = preprocessor.transform(X_val)
        
        # 1. Tối ưu MAE
        def obj_mae(trial):
            params = {}
            if name == 'Hist Gradient Boosting':
                params['max_iter'] = trial.suggest_int('max_iter', 100, 300, step=100)
                params['learning_rate'] = trial.suggest_float('learning_rate', 0.05, 0.2)
                params['max_depth'] = trial.suggest_int('max_depth', 6, 12)
            elif name == 'LightGBM':
                params['n_estimators'] = trial.suggest_int('n_estimators', 100, 300, step=100)
                params['learning_rate'] = trial.suggest_float('learning_rate', 0.05, 0.2)
                params['max_depth'] = trial.suggest_int('max_depth', 6, 12)
                params['num_leaves'] = trial.suggest_int('num_leaves', 31, 63)
            elif name == 'XGBoost':
                params['n_estimators'] = trial.suggest_int('n_estimators', 100, 300, step=100)
                params['learning_rate'] = trial.suggest_float('learning_rate', 0.05, 0.2)
                params['max_depth'] = trial.suggest_int('max_depth', 4, 8)
            elif name == 'CatBoost':
                params['iterations'] = trial.suggest_int('iterations', 100, 200, step=100)
                params['learning_rate'] = trial.suggest_float('learning_rate', 0.05, 0.2)
                params['depth'] = trial.suggest_int('depth', 4, 8)
                
            model = create_model_instance(name, params)
            model.fit(X_train_pre, y_train_tuned)
            pred = model.predict(X_val_pre)
            if target_mode == 'log':
                pred = np.expm1(pred)
                
            return mean_absolute_error(y_val, pred)
            
        study_mae = optuna.create_study(direction="minimize")
        study_mae.optimize(obj_mae, n_trials=8)
        tuned_params_mae[name] = study_mae.best_params
        print(f" ✓ {name} (Tối ưu MAE): {study_mae.best_params}")

        # 2. Tối ưu RMSE
        def obj_rmse(trial):
            params = {}
            if name == 'Hist Gradient Boosting':
                params['max_iter'] = trial.suggest_int('max_iter', 100, 300, step=100)
                params['learning_rate'] = trial.suggest_float('learning_rate', 0.05, 0.2)
                params['max_depth'] = trial.suggest_int('max_depth', 6, 12)
            elif name == 'LightGBM':
                params['n_estimators'] = trial.suggest_int('n_estimators', 100, 300, step=100)
                params['learning_rate'] = trial.suggest_float('learning_rate', 0.05, 0.2)
                params['max_depth'] = trial.suggest_int('max_depth', 6, 12)
                params['num_leaves'] = trial.suggest_int('num_leaves', 31, 63)
            elif name == 'XGBoost':
                params['n_estimators'] = trial.suggest_int('n_estimators', 100, 300, step=100)
                params['learning_rate'] = trial.suggest_float('learning_rate', 0.05, 0.2)
                params['max_depth'] = trial.suggest_int('max_depth', 4, 8)
            elif name == 'CatBoost':
                params['iterations'] = trial.suggest_int('iterations', 100, 200, step=100)
                params['learning_rate'] = trial.suggest_float('learning_rate', 0.05, 0.2)
                params['depth'] = trial.suggest_int('depth', 4, 8)
                
            model = create_model_instance(name, params)
            model.fit(X_train_pre, y_train_tuned)
            pred = model.predict(X_val_pre)
            if target_mode == 'log':
                pred = np.expm1(pred)
                
            return np.sqrt(mean_squared_error(y_val, pred))
            
        study_rmse = optuna.create_study(direction="minimize")
        study_rmse.optimize(obj_rmse, n_trials=8)
        tuned_params_rmse[name] = study_rmse.best_params
        print(f" ✓ {name} (Tối ưu RMSE): {study_rmse.best_params}")
else:
    print("Không có Optuna. Sử dụng bộ tham số mặc định được tối ưu hóa sơ bộ.")
    # Fallback params
    for name in tuning_models:
        tuned_params_mae[name] = {'learning_rate': 0.1}
        tuned_params_rmse[name] = {'learning_rate': 0.1}

print("\n=========================================================")
print(" PHẦN 5: XÂY DỰNG CÁC PIPELINE NÂNG CAO")
print("=========================================================")

# Lưu trữ kết quả đánh giá cuối cùng của các pipeline trên Test Set
pipeline_test_metrics = []
final_predictions_test = {}

# Khởi tạo mô hình cơ sở tốt nhất để so sánh
best_base_mae_model_name = 'LightGBM' if LIGHTGBM_AVAILABLE else 'Hist Gradient Boosting'
best_base_r2_model_name = 'XGBoost' if XGBOOST_AVAILABLE else 'Hist Gradient Boosting'

print(f"Base model chosen for MAE: {best_base_mae_model_name}")
print(f"Base model chosen for R2/RMSE: {best_base_r2_model_name}")

# Hàm huấn luyện và đánh giá một pipeline hoàn chỉnh
def train_and_eval_pipeline(pipe_name, model_estimator, target_m, use_train_val=True):
    X_tr = X_train_val if use_train_val else X_train
    y_tr = y_train_val if use_train_val else y_train
    
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', model_estimator)
    ])
    
    if target_m == 'log':
        pipe.fit(X_tr, np.log1p(y_tr))
        pred_test = np.expm1(pipe.predict(X_test))
        pred_val = np.expm1(pipe.predict(X_val))
    else:
        pipe.fit(X_tr, y_tr)
        pred_test = pipe.predict(X_test)
        pred_val = pipe.predict(X_val)
        
    m_test = calculate_extended_metrics(y_test, pred_test)
    m_val = calculate_extended_metrics(y_val, pred_val)
    
    return pipe, pred_val, pred_test, m_val, m_test

# 1. Pipeline Cơ sở 1: Tối ưu MAE
base_mae_params = tuned_params_mae.get(best_base_mae_model_name, {})
base_mae_estimator = create_model_instance(best_base_mae_model_name, base_mae_params) if best_base_mae_model_name in tuning_models else base_models[best_base_mae_model_name]
target_mode_mae = best_target_mode.get(best_base_mae_model_name, 'log')

pipe_base_mae, val_pred_mae, test_pred_mae, _, metrics_base_mae = train_and_eval_pipeline(
    "Base MAE/MAPE Model", base_mae_estimator, target_mode_mae
)
pipeline_test_metrics.append({'Pipeline': 'Base (Best MAE/MAPE)', **metrics_base_mae})
final_predictions_test['Base MAE'] = test_pred_mae

# 2. Pipeline Cơ sở 2: Tối ưu R2/RMSE
base_r2_params = tuned_params_rmse.get(best_base_r2_model_name, {})
base_r2_estimator = create_model_instance(best_base_r2_model_name, base_r2_params) if best_base_r2_model_name in tuning_models else base_models[best_base_r2_model_name]
target_mode_r2 = best_target_mode.get(best_base_r2_model_name, 'original')

pipe_base_r2, val_pred_r2, test_pred_r2, _, metrics_base_r2 = train_and_eval_pipeline(
    "Base R2/RMSE Model", base_r2_estimator, target_mode_r2
)
pipeline_test_metrics.append({'Pipeline': 'Base (Best R2/RMSE)', **metrics_base_r2})
final_predictions_test['Base R2'] = test_pred_r2

# 3. Pipeline Hồi quy Đơn giá / m2
print("\n--- Đang huấn luyện Pipeline dự đoán Đơn giá/m² ---")
y_train_val_unit = y_train_val / X_train_val['Diện tích']
y_train_unit = y_train / X_train['Diện tích']
# Sử dụng mô hình tối ưu MAE làm base
pipe_unit = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', clone(base_mae_estimator))
])
if target_mode_mae == 'log':
    pipe_unit.fit(X_train_val, np.log1p(y_train_val_unit))
    pred_unit_test = np.expm1(pipe_unit.predict(X_test))
else:
    pipe_unit.fit(X_train_val, y_train_val_unit)
    pred_unit_test = pipe_unit.predict(X_test)
    
test_pred_unit_total = pred_unit_test * X_test['Diện tích']
metrics_unit = calculate_extended_metrics(y_test, test_pred_unit_total)
pipeline_test_metrics.append({'Pipeline': 'Unit Price Predictor', **metrics_unit})
final_predictions_test['Unit Price'] = test_pred_unit_total

# 4. Pipeline Hiệu chỉnh sai số 2 tầng (Residual Correction)
print("\n--- Đang huấn luyện Pipeline Hiệu chỉnh sai số (Residual Correction) ---")
# Bước 1: Train base model trên Train set duy nhất để tránh leakage
pipe_base_leakless = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', clone(base_mae_estimator))
])
if target_mode_mae == 'log':
    pipe_base_leakless.fit(X_train, np.log1p(y_train))
    val_pred_leakless = np.expm1(pipe_base_leakless.predict(X_val))
    train_pred_leakless = np.expm1(pipe_base_leakless.predict(X_train))
else:
    pipe_base_leakless.fit(X_train, y_train)
    val_pred_leakless = pipe_base_leakless.predict(X_val)
    train_pred_leakless = pipe_base_leakless.predict(X_train)

# Tính residual trên Train và Val
resid_train = y_train - train_pred_leakless
resid_val = y_val - val_pred_leakless

# Tạo đặc trưng cho residual model
def get_residual_features(X_data, pred_base, bin_edges=None):
    X_res = X_data.copy()
    X_res['pred_base'] = pred_base
    if bin_edges is None:
        bin_edges = np.percentile(pred_base, [0, 20, 40, 60, 80, 100])
        bin_edges = np.unique(bin_edges)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
    X_res['pred_base_binned'] = pd.cut(pred_base, bins=bin_edges, labels=False, include_lowest=True)
    return X_res, bin_edges

X_res_train, resid_bin_edges = get_residual_features(X_train, train_pred_leakless)
X_res_val, _ = get_residual_features(X_val, val_pred_leakless, bin_edges=resid_bin_edges)
X_res_train_val = pd.concat([X_res_train, X_res_val]).reset_index(drop=True)
resid_train_val = pd.concat([resid_train, resid_val]).reset_index(drop=True)

# Train residual correction model (sử dụng Ridge để tránh overfitting)
resid_preprocessor = ColumnTransformer(
    transformers=[('num', StandardScaler(), num_cols + ['pred_base'])],
    remainder='passthrough'
)
resid_model = Pipeline([
    ('preprocessor', resid_preprocessor),
    ('regressor', Ridge(alpha=10.0))
])
resid_model.fit(X_res_train_val, resid_train_val)

# Inference trên Test Set
pipe_base_final = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', clone(base_mae_estimator))
])
if target_mode_mae == 'log':
    pipe_base_final.fit(X_train_val, np.log1p(y_train_val))
    test_pred_base = np.expm1(pipe_base_final.predict(X_test))
else:
    pipe_base_final.fit(X_train_val, y_train_val)
    test_pred_base = pipe_base_final.predict(X_test)

X_res_test, _ = get_residual_features(X_test, test_pred_base, bin_edges=resid_bin_edges)
test_pred_resid = resid_model.predict(X_res_test)
test_pred_corrected = test_pred_base + test_pred_resid

metrics_corrected = calculate_extended_metrics(y_test, test_pred_corrected)
pipeline_test_metrics.append({'Pipeline': 'Residual Corrected Model', **metrics_corrected})
final_predictions_test['Residual Corrected'] = test_pred_corrected

# 5. Pipeline theo Phân khúc giá (Segmented Models - Phi Leakage)
print("\n--- Đang huấn luyện Pipeline phân đoạn (Segmented Model) ---")
# Dùng pred_base trên train_val để xác định phân khúc giá dự kiến
if target_mode_mae == 'log':
    train_val_pred_base = np.expm1(pipe_base_final.predict(X_train_val))
else:
    train_val_pred_base = pipe_base_final.predict(X_train_val)

# Phân chia thành 3 phân khúc theo tam phân vị của giá dự báo
q33 = np.percentile(train_val_pred_base, 33.3)
q66 = np.percentile(train_val_pred_base, 66.7)

def get_predicted_segment_idx(pred_val):
    if pred_val < q33: return 0
    elif pred_val <= q66: return 1
    return 2

train_val_seg_idx = np.array([get_predicted_segment_idx(p) for p in train_val_pred_base])

# Huấn luyện 3 mô hình con cho 3 phân khúc
segmented_pipes = {}
for seg_idx in range(3):
    mask = (train_val_seg_idx == seg_idx)
    if mask.sum() > 30:
        seg_model = clone(base_mae_estimator)
        seg_pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', seg_model)
        ])
        if target_mode_mae == 'log':
            seg_pipe.fit(X_train_val[mask], np.log1p(y_train_val[mask]))
        else:
            seg_pipe.fit(X_train_val[mask], y_train_val[mask])
        segmented_pipes[seg_idx] = seg_pipe
    else:
        # Fallback nếu quá ít mẫu
        segmented_pipes[seg_idx] = pipe_base_final

# Dự đoán phân khúc trên Test Set
test_pred_segmented = np.zeros(len(X_test))
for i in range(len(X_test)):
    pred_b = test_pred_base[i]
    seg_i = get_predicted_segment_idx(pred_b)
    # Dự đoán
    row_df = X_test.iloc[[i]]
    if target_mode_mae == 'log':
        test_pred_segmented[i] = np.expm1(segmented_pipes[seg_i].predict(row_df)[0])
    else:
        test_pred_segmented[i] = segmented_pipes[seg_i].predict(row_df)[0]

metrics_segmented = calculate_extended_metrics(y_test, test_pred_segmented)
pipeline_test_metrics.append({'Pipeline': 'Segmented Predictor', **metrics_segmented})
final_predictions_test['Segmented'] = test_pred_segmented

# 6. Pipeline Stacking
print("\n--- Đang huấn luyện Pipeline Stacking ---")
# Tạo dự đoán out-of-fold bằng cách sử dụng tập Train và Val
stack_models = {
    'LightGBM': Pipeline([('preprocessor', preprocessor), ('regressor', create_model_instance('LightGBM', tuned_params_mae.get('LightGBM', {})) if LIGHTGBM_AVAILABLE else base_models['Hist Gradient Boosting'])]),
    'XGBoost': Pipeline([('preprocessor', preprocessor), ('regressor', create_model_instance('XGBoost', tuned_params_rmse.get('XGBoost', {})) if XGBOOST_AVAILABLE else base_models['Hist Gradient Boosting'])]),
    'CatBoost': Pipeline([('preprocessor', preprocessor), ('regressor', create_model_instance('CatBoost', tuned_params_mae.get('CatBoost', {})) if CATBOOST_AVAILABLE else base_models['Hist Gradient Boosting'])]),
    'HistGB': Pipeline([('preprocessor', preprocessor), ('regressor', create_model_instance('Hist Gradient Boosting', tuned_params_mae.get('Hist Gradient Boosting', {})))])
}

val_preds_stack = {}
test_preds_stack = {}
fitted_stack_models = {}

for m_name, pipe_stack in stack_models.items():
    # Fit trên Train
    if best_target_mode.get(m_name, 'log') == 'log':
        pipe_stack.fit(X_train, np.log1p(y_train))
        val_preds_stack[m_name] = np.expm1(pipe_stack.predict(X_val))
    else:
        pipe_stack.fit(X_train, y_train)
        val_preds_stack[m_name] = pipe_stack.predict(X_val)
        
    # Fit lại trên Train+Val để dự đoán trên Test
    pipe_stack_final = clone(pipe_stack)
    if best_target_mode.get(m_name, 'log') == 'log':
        pipe_stack_final.fit(X_train_val, np.log1p(y_train_val))
        test_preds_stack[m_name] = np.expm1(pipe_stack_final.predict(X_test))
    else:
        pipe_stack_final.fit(X_train_val, y_train_val)
        test_preds_stack[m_name] = pipe_stack_final.predict(X_test)
    fitted_stack_models[m_name] = pipe_stack_final

# Tập dữ liệu meta-features
X_meta_val = pd.DataFrame(val_preds_stack)
X_meta_test = pd.DataFrame(test_preds_stack)

# Huấn luyện Meta-model (Ridge) trên tập Validation
meta_model = Ridge(alpha=1.0)
meta_model.fit(X_meta_val, y_val)

test_pred_stack = meta_model.predict(X_meta_test)
metrics_stack = calculate_extended_metrics(y_test, test_pred_stack)
pipeline_test_metrics.append({'Pipeline': 'Stacking Regressor', **metrics_stack})
final_predictions_test['Stacking'] = test_pred_stack

# In bảng so sánh các Pipeline trên Test Set
pipeline_comparison_df = pd.DataFrame(pipeline_test_metrics)
print("\nBẢNG SO SÁNH HIỆU NĂNG CÁC PIPELINE TRÊN TEST SET:")
print(pipeline_comparison_df[['Pipeline', 'R2', 'MAE', 'RMSE', 'MAPE (%)', 'MedAE', 'Mean Bias', 'Median Residual']].to_string(index=False))

# Xác định mô hình tốt nhất cho 2 chế độ:
# Chế độ 1: best_r2_rmse (R2 cao nhất)
best_r2_pipe_row = pipeline_comparison_df.sort_values(by='R2', ascending=False).iloc[0]
best_r2_pipe_name = best_r2_pipe_row['Pipeline']
print(f"\n=> [best_r2_rmse] Mô hình tối ưu phương sai: {best_r2_pipe_name} (R2: {best_r2_pipe_row['R2']:.4f}, RMSE: {best_r2_pipe_row['RMSE']:.4f})")

# Chế độ 2: best_mae_mape (MAE thấp nhất)
best_mae_pipe_row = pipeline_comparison_df.sort_values(by='MAE', ascending=True).iloc[0]
best_mae_pipe_name = best_mae_pipe_row['Pipeline']
print(f"=> [best_mae_mape] Mô hình tối ưu thực tế cho demo: {best_mae_pipe_name} (MAE: {best_mae_pipe_row['MAE']:.4f}, MAPE: {best_mae_pipe_row['MAPE (%)']:.2f}%)")

# Định nghĩa hàm đóng gói mô hình
def package_model(pipe_name):
    if pipe_name == 'Base (Best MAE/MAPE)':
        return {
            'type': 'base',
            'pipeline': pipe_base_mae,
            'target_mode': target_mode_mae,
            'model_name': best_base_mae_model_name
        }
    elif pipe_name == 'Base (Best R2/RMSE)':
        return {
            'type': 'base',
            'pipeline': pipe_base_r2,
            'target_mode': target_mode_r2,
            'model_name': best_base_r2_model_name
        }
    elif pipe_name == 'Unit Price Predictor':
        return {
            'type': 'unit_price',
            'pipeline': pipe_unit,
            'target_mode': target_mode_mae,
            'model_name': f"{best_base_mae_model_name} (Unit Price)"
        }
    elif pipe_name == 'Residual Corrected Model':
        return {
            'type': 'residual_corrected',
            'pipeline': pipe_base_final,
            'resid_model': resid_model,
            'bin_edges': resid_bin_edges,
            'target_mode': target_mode_mae,
            'model_name': f"{best_base_mae_model_name} (Resid Corrected)"
        }
    elif pipe_name == 'Segmented Predictor':
        return {
            'type': 'segmented',
            'segmented_pipes': segmented_pipes,
            'q33': q33,
            'q66': q66,
            'pipe_base': pipe_base_final,
            'target_mode_mae': target_mode_mae,
            'model_name': f"{best_base_mae_model_name} (Segmented)"
        }
    elif pipe_name == 'Stacking Regressor':
        return {
            'type': 'stacking',
            'stack_models': fitted_stack_models,
            'meta_model': meta_model,
            'best_target_modes': best_target_mode,
            'model_name': 'Stacking Regressor'
        }
    else:
        raise ValueError(f"Unknown pipeline name: {pipe_name}")

# Ghi lại best_model.pkl chứa cả 2 chế độ dự báo
best_model_save_path = os.path.join(output_dir, 'best_model.pkl')
with open(best_model_save_path, 'wb') as f:
    pickle.dump({
        'features': list(X.columns),
        'best_mae_mape': package_model(best_mae_pipe_name),
        'best_r2_rmse': package_model(best_r2_pipe_name)
    }, f)
print(f"\nĐã lưu mô hình tối ưu cho cả 2 mục tiêu vào: {best_model_save_path}")

# Lưu thêm metadata json
best_model_info_path = os.path.join(output_dir, 'best_model_info.json')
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

# Ghi model_metrics.csv
pipeline_comparison_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'), index=False)

print("\n=========================================================")
print(" PHẦN 6: PHÂN TÍCH ĐỘ ỔN ĐỊNH BẰNG NHIỀU RANDOM SEEDS")
print("=========================================================")

seeds = [21, 42, 2024, 2025, 2311]
seed_results = []

for seed in seeds:
    # Chia lại dữ liệu
    X_tr_val, X_te, y_tr_val, y_te = train_test_split(X, y, test_size=0.15, random_state=seed)
    
    # Huấn luyện mô hình cơ sở tối ưu trên tập Train+Val
    pipe_seed = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', clone(base_mae_estimator))
    ])
    
    if target_mode_mae == 'log':
        pipe_seed.fit(X_tr_val, np.log1p(y_tr_val))
        pred_te = np.expm1(pipe_seed.predict(X_te))
    else:
        pipe_seed.fit(X_tr_val, y_tr_val)
        pred_te = pipe_seed.predict(X_te)
        
    m_te = calculate_extended_metrics(y_te, pred_te)
    seed_results.append({
        'Seed': seed, 'R2': m_te['R2'], 'MAE': m_te['MAE'],
        'RMSE': m_te['RMSE'], 'MAPE (%)': m_te['MAPE (%)']
    })

seed_results_df = pd.DataFrame(seed_results)
seed_results_df.to_csv(os.path.join(output_dir, 'model_stability_by_seed.csv'), index=False)
print("Đã lưu bảng phân tích độ ổn định vào Output/model_stability_by_seed.csv")
print(seed_results_df.to_string(index=False))

# Tính trung bình và độ lệch chuẩn
print("\nTHỐNG KÊ ĐỘ ỔN ĐỊNH QUA CÁC SEEDS:")
for col in ['R2', 'MAE', 'RMSE', 'MAPE (%)']:
    print(f" - {col:<10}: Mean = {seed_results_df[col].mean():.4f} | Std = {seed_results_df[col].std():.4f}")

print("\n=========================================================")
print(" PHẦN 7: BÁO CÁO PHÂN TÍCH LỖI CHI TIẾT (ERROR ANALYSIS)")
print("=========================================================")

# Lấy giá trị dự đoán của mô hình được chọn làm mô hình tối ưu MAE trên Test set
pipe_to_pred_key = {
    'Base (Best MAE/MAPE)': 'Base MAE',
    'Base (Best R2/RMSE)': 'Base R2',
    'Unit Price Predictor': 'Unit Price',
    'Residual Corrected Model': 'Residual Corrected',
    'Segmented Predictor': 'Segmented',
    'Stacking Regressor': 'Stacking'
}
chosen_predictions = final_predictions_test[pipe_to_pred_key[best_mae_pipe_name]]
residuals_final = y_test - chosen_predictions

best_mae_pkg = package_model(best_mae_pipe_name)
best_overall_name = best_mae_pkg['model_name']
best_overall_target = best_mae_pkg.get('target_mode', 'original')

# 1. Bảng 1: Phân tích lỗi theo Phân khúc giá
# Sử dụng tam phân vị thực tế để chia nhóm giá trị
q33_test = np.percentile(y_test, 33.3)
q66_test = np.percentile(y_test, 66.7)

def categorize_price(price):
    if price < q33_test: return f"Thấp (< {q33_test:.2f} tỷ)"
    elif price <= q66_test: return f"Trung bình ({q33_test:.2f} - {q66_test:.2f} tỷ)"
    return f"Cao (> {q66_test:.2f} tỷ)"

test_price_cats = y_test.apply(categorize_price)
error_price_records = []
for cat in sorted(test_price_cats.unique()):
    mask = (test_price_cats == cat)
    n_samples = mask.sum()
    mae_cat = mean_absolute_error(y_test[mask], chosen_predictions[mask])
    mape_cat = np.mean(np.abs((y_test[mask] - chosen_predictions[mask]) / np.clip(y_test[mask], 0.01, None))) * 100
    rmse_cat = np.sqrt(mean_squared_error(y_test[mask], chosen_predictions[mask]))
    med_res = np.median(y_test[mask] - chosen_predictions[mask])
    mean_res = np.mean(y_test[mask] - chosen_predictions[mask])
    
    error_price_records.append({
        'Phân khúc': cat, 'Số mẫu': n_samples, 'MAE': mae_cat, 'MAPE (%)': mape_cat,
        'RMSE': rmse_cat, 'Median residual': med_res, 'Mean residual': mean_res
    })

error_price_df = pd.DataFrame(error_price_records)
error_price_df.to_csv(os.path.join(output_dir, 'error_by_price_segment.csv'), index=False)

# 2. Bảng 2: Phân tích lỗi theo Quận/Huyện
district_cols = [c for c in X_test.columns if c.startswith('Quận_') or c.startswith('Quận_Huyện ')]
test_districts = X_test[district_cols].idxmax(axis=1).str.replace('Quận_', '')

error_dist_records = []
for dist in sorted(test_districts.unique()):
    mask = (test_districts == dist)
    n_samples = mask.sum()
    label = dist
    if n_samples < 30:
        label += " (ít mẫu, chỉ tham khảo)"
        
    mae_dist = mean_absolute_error(y_test[mask], chosen_predictions[mask])
    mape_dist = np.mean(np.abs((y_test[mask] - chosen_predictions[mask]) / np.clip(y_test[mask], 0.01, None))) * 100
    rmse_dist = np.sqrt(mean_squared_error(y_test[mask], chosen_predictions[mask]))
    med_res = np.median(y_test[mask] - chosen_predictions[mask])
    mean_res = np.mean(y_test[mask] - chosen_predictions[mask])
    
    error_dist_records.append({
        'Quận/Huyện': label, 'Số mẫu Test': n_samples, 'MAE': mae_dist, 'MAPE (%)': mape_dist,
        'RMSE': rmse_dist, 'Median residual': med_res, 'Mean residual': mean_res
    })

error_dist_df = pd.DataFrame(error_dist_records)
error_dist_df.to_csv(os.path.join(output_dir, 'error_by_district.csv'), index=False)

# 3. Bảng 3: Phân tích lỗi theo diện tích
def categorize_area(area):
    if area < 30: return "<30m²"
    elif area < 40: return "30-40m²"
    elif area < 50: return "40-50m²"
    elif area < 70: return "50-70m²"
    return ">=70m²"

test_area_cats = X_test['Diện tích'].apply(categorize_area)
error_area_records = []
for cat in sorted(test_area_cats.unique()):
    mask = (test_area_cats == cat)
    n_samples = mask.sum()
    mae_cat = mean_absolute_error(y_test[mask], chosen_predictions[mask])
    mape_cat = np.mean(np.abs((y_test[mask] - chosen_predictions[mask]) / np.clip(y_test[mask], 0.01, None))) * 100
    med_res = np.median(y_test[mask] - chosen_predictions[mask])
    
    error_area_records.append({
        'Nhóm diện tích': cat, 'Số mẫu': n_samples, 'MAE': mae_cat, 'MAPE (%)': mape_cat, 'Median residual': med_res
    })

error_area_df = pd.DataFrame(error_area_records)
error_area_df.to_csv(os.path.join(output_dir, 'error_by_area_group.csv'), index=False)

print("\nĐã tạo xong các bảng phân tích lỗi và ghi ra file CSV.")

# 4. Ghi file test_result.txt báo cáo chi tiết
test_result_path = os.path.join(output_dir, 'test_result.txt')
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

print("\n=========================================================")
print(" PHẦN 8: XUẤT CÁC BIỂU ĐỒ CHUYÊN SÂU NÂNG CAO")
print("=========================================================")

sns.set_theme(style="whitegrid")

# Định nghĩa thứ tự các phân khúc giá để vẽ biểu đồ
order = [f"Thấp (< {q33_test:.2f} tỷ)", f"Trung bình ({q33_test:.2f} - {q66_test:.2f} tỷ)", f"Cao (> {q66_test:.2f} tỷ)"]

# 1. model_comparison_boxplot.png
plt.figure(figsize=(12, 6))
error_comp_df = pd.DataFrame(val_absolute_errors)
sns.boxplot(data=error_comp_df, orient='h', palette='Set2')
plt.title('So sánh phân phối sai số tuyệt đối của các mô hình (Validation Set)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
plt.xlabel('Sai số tuyệt đối (Tỷ đồng)', fontsize=10)
plt.ylabel('Mô hình', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'model_comparison_boxplot.png'), dpi=300)
plt.close()

# 2. evaluation_plots.png (Residual boxplot, Actual vs Predicted, Residual Histogram)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
# Scatter Actual vs Predicted
sns.scatterplot(x=y_test, y=chosen_predictions, alpha=0.4, color='#1f77b4', ax=axes[0, 0])
lims = [min(y_test.min(), chosen_predictions.min()), max(y_test.max(), chosen_predictions.max())]
axes[0, 0].plot(lims, lims, 'r--', alpha=0.75, zorder=3, label='Y_true = Y_pred')
axes[0, 0].set_title('So sánh Thực tế vs Dự đoán (Test Set)', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Thực tế (Tỷ đồng)', fontsize=10)
axes[0, 0].set_ylabel('Dự đoán (Tỷ đồng)', fontsize=10)
axes[0, 0].legend()

# Residual Boxplot
sns.boxplot(y=residuals_final, color='#ff7f0e', width=0.4, ax=axes[0, 1])
axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[0, 1].set_title('Phân phối Sai số Dự đoán (Residuals)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Sai số (Thực tế - Dự đoán)', fontsize=10)

# Residual Histogram
sns.histplot(residuals_final, kde=True, color='green', bins=50, ax=axes[1, 0])
axes[1, 0].axvline(0, color='red', linestyle='--', linewidth=1.5)
axes[1, 0].set_title('Phân phối Tần suất Sai số (Residual Histogram)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Sai số (Thực tế - Dự đoán)', fontsize=10)
axes[1, 0].set_ylabel('Tần suất', fontsize=10)

# Residuals vs Diện tích
sns.scatterplot(x=X_test['Diện tích'], y=residuals_final, alpha=0.3, color='purple', ax=axes[1, 1])
axes[1, 1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[1, 1].set_title('Sai số theo Diện tích\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Diện tích (m²)', fontsize=10)
axes[1, 1].set_ylabel('Sai số (Thực tế - Dự đoán)', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'evaluation_plots.png'), dpi=300)
plt.close()

# 3. residual_analysis.png (Sai số theo Phân khúc giá & Sai số theo quận/huyện)
fig, axes = plt.subplots(2, 1, figsize=(14, 12))
sns.boxplot(x=test_price_cats, y=residuals_final, order=order, palette='Set3', ax=axes[0])
axes[0].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[0].set_title('Sai số dự đoán theo khoảng giá\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Sai số (Tỷ đồng)', fontsize=10)

unique_dists = sorted(test_districts.unique())
sns.boxplot(x=test_districts, y=residuals_final, hue=test_districts, palette='coolwarm', legend=False, ax=axes[1])
axes[1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[1].set_title('Sai số dự đoán theo khu vực Quận/Huyện\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Sai số (Tỷ đồng)', fontsize=10)
axes[1].set_xticks(range(len(unique_dists)))
axes[1].set_xticklabels(unique_dists, rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'residual_analysis.png'), dpi=300)
plt.close()

# 4. error_by_price_segment.png
plt.figure(figsize=(10, 6))
sns.boxplot(x=test_price_cats, y=residuals_final, order=order, palette='Set3')
plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
plt.title('Sai số theo phân khúc giá (Residual = Actual - Predicted)', fontsize=12, fontweight='bold')
plt.xlabel('Phân khúc giá nhà thực tế', fontsize=10)
plt.ylabel('Sai số (Tỷ đồng)', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'error_by_price_segment.png'), dpi=300)
plt.close()

# 5. error_by_district.png
plt.figure(figsize=(14, 6))
sns.boxplot(x=test_districts, y=residuals_final, hue=test_districts, palette='coolwarm', legend=False)
plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
plt.title('Sai số theo Quận/Huyện (Residual = Actual - Predicted)', fontsize=12, fontweight='bold')
plt.xlabel('Quận/Huyện', fontsize=10)
plt.ylabel('Sai số (Tỷ đồng)', fontsize=10)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'error_by_district.png'), dpi=300)
plt.close()

# 6. error_by_area_group.png
plt.figure(figsize=(10, 6))
sns.boxplot(x=test_area_cats, y=residuals_final, order=sorted(test_area_cats.unique()), palette='pastel')
plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
plt.title('Sai số theo nhóm diện tích (Residual = Actual - Predicted)', fontsize=12, fontweight='bold')
plt.xlabel('Nhóm diện tích', fontsize=10)
plt.ylabel('Sai số (Tỷ đồng)', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'error_by_area_group.png'), dpi=300)
plt.close()

# 7. actual_vs_predicted_best_model.png
plt.figure(figsize=(8, 8))
sns.scatterplot(x=y_test, y=chosen_predictions, alpha=0.4, color='#1f77b4')
plt.plot(lims, lims, 'r--', alpha=0.75, zorder=3, label='Đường lý tưởng Y = X')
plt.title('Giá nhà Thực tế vs Dự đoán của Mô hình Tốt nhất\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
plt.xlabel('Giá thực tế (Tỷ đồng)', fontsize=10)
plt.ylabel('Giá dự đoán (Tỷ đồng)', fontsize=10)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'actual_vs_predicted_best_model.png'), dpi=300)
plt.close()

# 8. residual_histogram_best_model.png
plt.figure(figsize=(10, 6))
sns.histplot(residuals_final, kde=True, color='green', bins=50)
plt.axvline(0, color='red', linestyle='--', linewidth=1.5)
plt.title('Phân phối tần suất sai số (Residual Histogram)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
plt.xlabel('Sai số (Thực tế - Dự đoán) - Tỷ đồng', fontsize=10)
plt.ylabel('Số lượng mẫu', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'residual_histogram_best_model.png'), dpi=300)
plt.close()

# 9. calibration_by_price_segment.png (Độ lệch trung bình dự báo)
plt.figure(figsize=(8, 6))
avg_actual = y_test.groupby(test_price_cats).mean().reindex(order)
avg_pred = pd.Series(chosen_predictions, index=test_price_cats.index).groupby(test_price_cats).mean().reindex(order)
cal_df = pd.DataFrame({'Thực tế trung bình': avg_actual, 'Dự đoán trung bình': avg_pred})
cal_df.plot(kind='bar', color=['#1f77b4', '#ff7f0e'], figsize=(10, 6))
plt.title('Hiệu chuẩn trung bình theo phân khúc giá (Calibration)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
plt.ylabel('Giá trị (Tỷ đồng)', fontsize=10)
plt.xlabel('Phân khúc giá', fontsize=10)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'calibration_by_price_segment.png'), dpi=300)
plt.close()

print("Đã xuất đầy đủ 9 biểu đồ trực quan hóa sai số chuyên sâu.")

print("\n=========================================================")
print(" PHẦN 9: TÍNH ĐỘ QUAN TRỌNG CỦA ĐẶC TRƯNG VÀ LƯU KẾT QUẢ")
print("=========================================================")

# Tìm độ quan trọng đặc trưng (Feature Importance)
# Hầu hết các thư viện Boosting đều hỗ trợ feature_importances_
pipeline_to_inspect = None
if 'pipeline' in best_mae_pkg:
    pipeline_to_inspect = best_mae_pkg['pipeline']
elif 'pipe_base' in best_mae_pkg:
    pipeline_to_inspect = best_mae_pkg['pipe_base']
elif 'stack_models' in best_mae_pkg and 'LightGBM' in best_mae_pkg['stack_models']:
    pipeline_to_inspect = best_mae_pkg['stack_models']['LightGBM']

if pipeline_to_inspect is not None and hasattr(pipeline_to_inspect.named_steps['regressor'], 'feature_importances_'):
    importances = pipeline_to_inspect.named_steps['regressor'].feature_importances_
    feat_imp_df = pd.DataFrame({'Feature': list(X.columns), 'Importance': importances})
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(20)
    feat_imp_df.to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False)
    
    # Vẽ biểu đồ
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
    plt.title('Top 20 đặc trưng quan trọng nhất của mô hình tối ưu', fontsize=14, fontweight='bold')
    plt.xlabel('Độ quan trọng', fontsize=12)
    plt.ylabel('Đặc trưng', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
    plt.close()
    print("Đã lưu bảng và biểu đồ độ quan trọng đặc trưng.")
else:
    # Fallback rỗng
    feat_imp_df = pd.DataFrame({'Feature': ['Feature Importance not supported for this model'], 'Importance': [0.0]})
    feat_imp_df.to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False)

print("\nHOÀN THÀNH QUÁ TRÌNH TỐI ƯU HÓA VÀ ĐÁNH GIÁ MÔ HÌNH NÂNG CAO!")
