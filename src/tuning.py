import numpy as np
import pandas as pd
import warnings
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.base import clone

# Thiết lập tắt cảnh báo từ Optuna
OPTUNA_AVAILABLE = False
try:
    # pyrefly: ignore [missing-import]
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    pass

# Kiểm tra thư viện Regressor nâng cao
CATBOOST_AVAILABLE = False
LIGHTGBM_AVAILABLE = False
XGBOOST_AVAILABLE = False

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


def create_model_instance(name, params, random_state=42):
    """
    Tạo đối tượng regressor theo tên và tham số truyền vào.
    """
    if name == 'Hist Gradient Boosting':
        return HistGradientBoostingRegressor(random_state=random_state, **params)
    elif name == 'LightGBM':
        if LIGHTGBM_AVAILABLE:
            return LGBMRegressor(random_state=random_state, verbose=-1, n_jobs=-1, **params)
        else:
            return HistGradientBoostingRegressor(random_state=random_state, **params)
    elif name == 'XGBoost':
        if XGBOOST_AVAILABLE:
            return XGBRegressor(random_state=random_state, n_jobs=-1, **params)
        else:
            return HistGradientBoostingRegressor(random_state=random_state, **params)
    elif name == 'CatBoost':
        if CATBOOST_AVAILABLE:
            return CatBoostRegressor(random_state=random_state, verbose=0, thread_count=-1, **params)
        else:
            return HistGradientBoostingRegressor(random_state=random_state, **params)
    return None


def tune_hyperparameters(X_train, y_train, X_val, y_val, preprocessor, best_target_mode, tuning_models, random_state=42):
    """
    Tìm kiếm siêu tham số bằng Optuna cho các mô hình trong danh sách.
    Trả về bộ tham số tối ưu cho MAE và RMSE của mỗi mô hình.
    """
    tuned_params_mae = {}
    tuned_params_rmse = {}
    
    if not OPTUNA_AVAILABLE:
        print("Cảnh báo: Không tìm thấy thư viện Optuna. Sử dụng cấu hình tham số mặc định.")
        for name in tuning_models:
            tuned_params_mae[name] = {'learning_rate': 0.1}
            tuned_params_rmse[name] = {'learning_rate': 0.1}
        return tuned_params_mae, tuned_params_rmse
        
    print("Bắt đầu tối ưu hóa bằng Optuna...")
    # Tiền xử lý dữ liệu trước để tăng tốc độ tuning
    X_train_pre = preprocessor.fit_transform(X_train)
    X_val_pre = preprocessor.transform(X_val)
    
    for name in tuning_models:
        target_mode = best_target_mode.get(name, 'log')
        y_train_tuned = np.log1p(y_train) if target_mode == 'log' else y_train
        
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
                
            model = create_model_instance(name, params, random_state=random_state)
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
                
            model = create_model_instance(name, params, random_state=random_state)
            model.fit(X_train_pre, y_train_tuned)
            pred = model.predict(X_val_pre)
            if target_mode == 'log':
                pred = np.expm1(pred)
            return np.sqrt(mean_squared_error(y_val, pred))
            
        study_rmse = optuna.create_study(direction="minimize")
        study_rmse.optimize(obj_rmse, n_trials=8)
        tuned_params_rmse[name] = study_rmse.best_params
        print(f" ✓ {name} (Tối ưu RMSE): {study_rmse.best_params}")
        
    return tuned_params_mae, tuned_params_rmse
