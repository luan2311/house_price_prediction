import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from src.evaluation import calculate_extended_metrics
from src.tuning import (
    create_model_instance, 
    LIGHTGBM_AVAILABLE, 
    XGBOOST_AVAILABLE, 
    CATBOOST_AVAILABLE
)

def predict_with_packaged_model(model_pkg, input_df):
    """
    Thực hiện dự báo trên 1 dòng hoặc một DataFrame sử dụng gói cấu hình mô hình (model_pkg).
    Hỗ trợ tất cả các loại pipeline: base, unit_price, residual_corrected, segmented, stacking.
    """
    model_type = model_pkg['type']
    target_mode = model_pkg.get('target_mode', 'original')
    
    if model_type == 'base':
        pipe = model_pkg['pipeline']
        pred_raw = pipe.predict(input_df)[0]
        if target_mode == 'log':
            pred_price = np.expm1(pred_raw)
        else:
            pred_price = pred_raw
            
    elif model_type == 'unit_price':
        pipe = model_pkg['pipeline']
        pred_unit_raw = pipe.predict(input_df)[0]
        if target_mode == 'log':
            pred_unit = np.expm1(pred_unit_raw)
        else:
            pred_unit = pred_unit_raw
        # Nhân với Diện tích ở dòng đầu tiên
        area_val = input_df['Diện tích'].iloc[0]
        pred_price = pred_unit * area_val
        
    elif model_type == 'residual_corrected':
        pipe_base = model_pkg['pipeline']
        resid_model = model_pkg['resid_model']
        bin_edges = model_pkg['bin_edges']
        
        pred_base_raw = pipe_base.predict(input_df)[0]
        if target_mode == 'log':
            pred_base = np.expm1(pred_base_raw)
        else:
            pred_base = pred_base_raw
            
        # Tạo đặc trưng cho residual model
        X_res = input_df.copy()
        X_res['pred_base'] = pred_base
        X_res['pred_base_binned'] = pd.cut(pd.Series([pred_base]), bins=bin_edges, labels=False, include_lowest=True).iloc[0]
        
        # Lấy danh sách cột
        features_list = list(input_df.columns)
        res_features = features_list + ['pred_base', 'pred_base_binned']
        X_res = X_res[res_features]
        
        pred_resid = resid_model.predict(X_res)[0]
        pred_price = pred_base + pred_resid
        
    elif model_type == 'segmented':
        segmented_pipes = model_pkg['segmented_pipes']
        q33 = model_pkg['q33']
        q66 = model_pkg['q66']
        pipe_base = model_pkg['pipe_base']
        
        pred_base_raw = pipe_base.predict(input_df)[0]
        if target_mode == 'log':
            pred_base = np.expm1(pred_base_raw)
        else:
            pred_base = pred_base_raw
            
        if pred_base < q33:
            seg_i = 0
        elif pred_base <= q66:
            seg_i = 1
        else:
            seg_i = 2
            
        pred_seg_raw = segmented_pipes[seg_i].predict(input_df)[0]
        if target_mode == 'log':
            pred_price = np.expm1(pred_seg_raw)
        else:
            pred_price = pred_seg_raw
            
    elif model_type == 'stacking':
        stack_models = model_pkg['stack_models']
        meta_model = model_pkg['meta_model']
        best_target_modes = model_pkg['best_target_modes']
        
        preds_dict = {}
        for m_name, pipe in stack_models.items():
            pred_raw = pipe.predict(input_df)[0]
            if best_target_modes.get(m_name, 'log') == 'log':
                pred_val = np.expm1(pred_raw)
            else:
                pred_val = pred_raw
            preds_dict[m_name] = pred_val
            
        X_meta = pd.DataFrame([preds_dict])
        pred_price = meta_model.predict(X_meta)[0]
        
    else:
        pred_price = 0.0
        
    return max(0.0, pred_price)


def train_and_eval_pipeline(pipe_name, model_estimator, preprocessor, X_train, y_train, X_val, y_val, X_train_val, y_train_val, X_test, y_test, target_m):
    """
    Huấn luyện pipeline trên tập Train_Val và đánh giá trên tập Validation & Test.
    """
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', model_estimator)
    ])
    
    if target_m == 'log':
        pipe.fit(X_train_val, np.log1p(y_train_val))
        pred_test = np.expm1(pipe.predict(X_test))
        pred_val = np.expm1(pipe.predict(X_val))
    else:
        pipe.fit(X_train_val, y_train_val)
        pred_test = pipe.predict(X_test)
        pred_val = pipe.predict(X_val)
        
    metrics_test = calculate_extended_metrics(y_test, pred_test, n_features=X_test.shape[1])
    metrics_val = calculate_extended_metrics(y_val, pred_val, n_features=X_val.shape[1])
    return pipe, pred_val, pred_test, metrics_val, metrics_test


def get_residual_features(X_data, pred_base, bin_edges=None):
    """
    Tạo các đặc trưng bổ sung cho residual correction.
    """
    X_res = X_data.copy()
    X_res['pred_base'] = pred_base
    if bin_edges is None:
        bin_edges = np.percentile(pred_base, [0, 20, 40, 60, 80, 100])
        bin_edges = np.unique(bin_edges)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
    X_res['pred_base_binned'] = pd.cut(pred_base, bins=bin_edges, labels=False, include_lowest=True)
    return X_res, bin_edges


def train_all_pipelines(
    X_train, y_train, X_val, y_val, X_train_val, y_train_val, X_test, y_test,
    preprocessor, num_cols, tuned_params_mae, tuned_params_rmse, best_target_mode, base_models, random_state=42
):
    """
    Huấn luyện và đóng gói tất cả các mô hình nâng cao:
    - Base MAE
    - Base R2
    - Unit Price Predictor
    - Residual Corrected Model
    - Segmented Predictor
    - Stacking Regressor
    """
    pipeline_test_metrics = []
    final_predictions_test = {}
    val_preds = {}
    
    best_base_mae_model_name = 'LightGBM' if LIGHTGBM_AVAILABLE else 'Hist Gradient Boosting'
    best_base_r2_model_name = 'XGBoost' if XGBOOST_AVAILABLE else 'Hist Gradient Boosting'
    
    print(f"Mô hình cơ sở tối ưu chọn cho MAE: {best_base_mae_model_name}")
    print(f"Mô hình cơ sở tối ưu chọn cho R2/RMSE: {best_base_r2_model_name}")
    
    # 1. Pipeline Cơ sở 1: Tối ưu MAE
    base_mae_params = tuned_params_mae.get(best_base_mae_model_name, {})
    if best_base_mae_model_name in tuned_params_mae:
        base_mae_estimator = create_model_instance(best_base_mae_model_name, base_mae_params, random_state)
    else:
        base_mae_estimator = base_models[best_base_mae_model_name]
    target_mode_mae = best_target_mode.get(best_base_mae_model_name, 'log')
    
    pipe_base_mae, val_pred_mae, test_pred_mae, _, metrics_base_mae = train_and_eval_pipeline(
        "Base MAE/MAPE Model", base_mae_estimator, preprocessor,
        X_train, y_train, X_val, y_val, X_train_val, y_train_val, X_test, y_test, target_mode_mae
    )
    pipeline_test_metrics.append({'Pipeline': 'Base (Best MAE/MAPE)', **metrics_base_mae})
    final_predictions_test['Base MAE'] = test_pred_mae
    val_preds['Base MAE'] = val_pred_mae
    
    # 2. Pipeline Cơ sở 2: Tối ưu R2/RMSE
    base_r2_params = tuned_params_rmse.get(best_base_r2_model_name, {})
    if best_base_r2_model_name in tuned_params_rmse:
        base_r2_estimator = create_model_instance(best_base_r2_model_name, base_r2_params, random_state)
    else:
        base_r2_estimator = base_models[best_base_r2_model_name]
    target_mode_r2 = best_target_mode.get(best_base_r2_model_name, 'original')
    
    pipe_base_r2, val_pred_r2, test_pred_r2, _, metrics_base_r2 = train_and_eval_pipeline(
        "Base R2/RMSE Model", base_r2_estimator, preprocessor,
        X_train, y_train, X_val, y_val, X_train_val, y_train_val, X_test, y_test, target_mode_r2
    )
    pipeline_test_metrics.append({'Pipeline': 'Base (Best R2/RMSE)', **metrics_base_r2})
    final_predictions_test['Base R2'] = test_pred_r2
    val_preds['Base R2'] = val_pred_r2

    # 3. Pipeline Đơn giá / m2
    print("\n--- Đang huấn luyện Pipeline dự đoán Đơn giá/m² ---")
    y_train_val_unit = y_train_val / X_train_val['Diện tích']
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
    metrics_unit = calculate_extended_metrics(y_test, test_pred_unit_total, n_features=X_test.shape[1])
    pipeline_test_metrics.append({'Pipeline': 'Unit Price Predictor', **metrics_unit})
    final_predictions_test['Unit Price'] = test_pred_unit_total

    # 4. Pipeline Hiệu chỉnh sai số 2 tầng (Residual Correction)
    print("\n--- Đang huấn luyện Pipeline Hiệu chỉnh sai số (Residual Correction) ---")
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

    resid_train = y_train - train_pred_leakless
    resid_val = y_val - val_pred_leakless

    X_res_train, resid_bin_edges = get_residual_features(X_train, train_pred_leakless)
    X_res_val, _ = get_residual_features(X_val, val_pred_leakless, bin_edges=resid_bin_edges)
    X_res_train_val = pd.concat([X_res_train, X_res_val]).reset_index(drop=True)
    resid_train_val = pd.concat([resid_train, resid_val]).reset_index(drop=True)

    resid_preprocessor = ColumnTransformer(
        transformers=[('num', StandardScaler(), num_cols + ['pred_base'])],
        remainder='passthrough'
    )
    resid_model = Pipeline([
        ('preprocessor', resid_preprocessor),
        ('regressor', Ridge(alpha=10.0))
    ])
    resid_model.fit(X_res_train_val, resid_train_val)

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

    metrics_corrected = calculate_extended_metrics(y_test, test_pred_corrected, n_features=X_test.shape[1])
    pipeline_test_metrics.append({'Pipeline': 'Residual Corrected Model', **metrics_corrected})
    final_predictions_test['Residual Corrected'] = test_pred_corrected

    # 5. Pipeline theo Phân khúc giá (Segmented Model)
    print("\n--- Đang huấn luyện Pipeline phân đoạn (Segmented Model) ---")
    if target_mode_mae == 'log':
        train_val_pred_base = np.expm1(pipe_base_final.predict(X_train_val))
    else:
        train_val_pred_base = pipe_base_final.predict(X_train_val)

    q33 = np.percentile(train_val_pred_base, 33.3)
    q66 = np.percentile(train_val_pred_base, 66.7)

    def get_predicted_segment_idx(pred_val):
        if pred_val < q33: return 0
        elif pred_val <= q66: return 1
        return 2

    train_val_seg_idx = np.array([get_predicted_segment_idx(p) for p in train_val_pred_base])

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
            segmented_pipes[seg_idx] = pipe_base_final

    test_pred_segmented = np.zeros(len(X_test))
    for i in range(len(X_test)):
        pred_b = test_pred_base[i]
        seg_i = get_predicted_segment_idx(pred_b)
        row_df = X_test.iloc[[i]]
        if target_mode_mae == 'log':
            test_pred_segmented[i] = np.expm1(segmented_pipes[seg_i].predict(row_df)[0])
        else:
            test_pred_segmented[i] = segmented_pipes[seg_i].predict(row_df)[0]

    metrics_segmented = calculate_extended_metrics(y_test, test_pred_segmented, n_features=X_test.shape[1])
    pipeline_test_metrics.append({'Pipeline': 'Segmented Predictor', **metrics_segmented})
    final_predictions_test['Segmented'] = test_pred_segmented

    # 6. Pipeline Stacking
    print("\n--- Đang huấn luyện Pipeline Stacking ---")
    stack_models = {
        'LightGBM': Pipeline([('preprocessor', preprocessor), ('regressor', create_model_instance('LightGBM', tuned_params_mae.get('LightGBM', {}), random_state) if LIGHTGBM_AVAILABLE else base_models['Hist Gradient Boosting'])]),
        'XGBoost': Pipeline([('preprocessor', preprocessor), ('regressor', create_model_instance('XGBoost', tuned_params_rmse.get('XGBoost', {}), random_state) if XGBOOST_AVAILABLE else base_models['Hist Gradient Boosting'])]),
        'CatBoost': Pipeline([('preprocessor', preprocessor), ('regressor', create_model_instance('CatBoost', tuned_params_mae.get('CatBoost', {}), random_state) if CATBOOST_AVAILABLE else base_models['Hist Gradient Boosting'])]),
        'HistGB': Pipeline([('preprocessor', preprocessor), ('regressor', create_model_instance('Hist Gradient Boosting', tuned_params_mae.get('Hist Gradient Boosting', {}), random_state))])
    }

    val_preds_stack = {}
    test_preds_stack = {}
    fitted_stack_models = {}

    for m_name, pipe_stack in stack_models.items():
        if best_target_mode.get(m_name, 'log') == 'log':
            pipe_stack.fit(X_train, np.log1p(y_train))
            val_preds_stack[m_name] = np.expm1(pipe_stack.predict(X_val))
        else:
            pipe_stack.fit(X_train, y_train)
            val_preds_stack[m_name] = pipe_stack.predict(X_val)
            
        pipe_stack_final = clone(pipe_stack)
        if best_target_mode.get(m_name, 'log') == 'log':
            pipe_stack_final.fit(X_train_val, np.log1p(y_train_val))
            test_preds_stack[m_name] = np.expm1(pipe_stack_final.predict(X_test))
        else:
            pipe_stack_final.fit(X_train_val, y_train_val)
            test_preds_stack[m_name] = pipe_stack_final.predict(X_test)
        fitted_stack_models[m_name] = pipe_stack_final

    X_meta_val = pd.DataFrame(val_preds_stack)
    X_meta_test = pd.DataFrame(test_preds_stack)

    meta_model = Ridge(alpha=1.0)
    meta_model.fit(X_meta_val, y_val)

    test_pred_stack = meta_model.predict(X_meta_test)
    metrics_stack = calculate_extended_metrics(y_test, test_pred_stack, n_features=X_test.shape[1])
    pipeline_test_metrics.append({'Pipeline': 'Stacking Regressor', **metrics_stack})
    final_predictions_test['Stacking'] = test_pred_stack

    # Lưu và đóng gói các model
    comparison_df = pd.DataFrame(pipeline_test_metrics)
    
    # helper package function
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

    best_mae_pipe_row = comparison_df.sort_values(by='MAE', ascending=True).iloc[0]
    best_mae_pipe_name = best_mae_pipe_row['Pipeline']
    best_r2_pipe_row = comparison_df.sort_values(by='R2', ascending=False).iloc[0]
    best_r2_pipe_name = best_r2_pipe_row['Pipeline']

    mae_pkg = package_model(best_mae_pipe_name)
    r2_pkg = package_model(best_r2_pipe_name)

    return {
        'comparison_df': comparison_df,
        'final_predictions_test': final_predictions_test,
        'val_preds': val_preds,
        'mae_pkg': mae_pkg,
        'r2_pkg': r2_pkg,
        'best_mae_pipe_name': best_mae_pipe_name,
        'best_mae_pipe_row': best_mae_pipe_row,
        'best_r2_pipe_name': best_r2_pipe_name,
        'best_r2_pipe_row': best_r2_pipe_row,
        'best_base_mae_model_name': best_base_mae_model_name,
        'target_mode_mae': target_mode_mae,
        'pipe_base_final': pipe_base_final
    }


def compare_target_transformations(base_models, preprocessor, X_train, y_train, X_val, y_val):
    """
    So sánh kết quả dự đoán khi huấn luyện trên Target gốc vs Target Log-transform
    """
    target_results = []
    best_target_mode = {}
    val_absolute_errors = {}
    
    for name, model in base_models.items():
        # 1. Dự đoán với Target gốc
        pipe_orig = Pipeline([('preprocessor', preprocessor), ('regressor', model)])
        pipe_orig.fit(X_train, y_train)
        pred_orig = pipe_orig.predict(X_val)
        m_orig = calculate_extended_metrics(y_val, pred_orig, n_features=X_val.shape[1])
        
        # 2. Dự đoán với Log-transform target
        pipe_log = Pipeline([('preprocessor', preprocessor), ('regressor', model)])
        pipe_log.fit(X_train, np.log1p(y_train))
        pred_log = np.expm1(pipe_log.predict(X_val))
        m_log = calculate_extended_metrics(y_val, pred_log, n_features=X_val.shape[1])
        
        target_results.append({
            'Model': name, 'Target': 'Original', 'R2': m_orig['R2'], 'Adjusted R2': m_orig.get('Adjusted R2', m_orig['R2']), 'MAE': m_orig['MAE'],
            'RMSE': m_orig['RMSE'], 'MAPE (%)': m_orig['MAPE (%)'], 'MedAE': m_orig['MedAE'],
            'Mean Bias': m_orig['Mean Bias'], 'Median Residual': m_orig['Median Residual']
        })
        target_results.append({
            'Model': name, 'Target': 'Log', 'R2': m_log['R2'], 'Adjusted R2': m_log.get('Adjusted R2', m_log['R2']), 'MAE': m_log['MAE'],
            'RMSE': m_log['RMSE'], 'MAPE (%)': m_log['MAPE (%)'], 'MedAE': m_log['MedAE'],
            'Mean Bias': m_log['Mean Bias'], 'Median Residual': m_log['Median Residual']
        })
        
        # Lưu lựa chọn xử lý target tối ưu cho MAE
        if m_log['MAE'] <= m_orig['MAE']:
            best_target_mode[name] = 'log'
            val_absolute_errors[name] = np.abs(y_val - pred_log)
        else:
            best_target_mode[name] = 'original'
            val_absolute_errors[name] = np.abs(y_val - pred_orig)
            
    return pd.DataFrame(target_results), best_target_mode, val_absolute_errors
