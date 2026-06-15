import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory

# Thêm thư mục cha vào sys.path để import các module từ src/
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.feature_engineering import reconstruct_features_for_row
from src.model_pipelines import predict_with_packaged_model

app = Flask(__name__)

# Tải mô hình đã được đóng gói từ Output/
MODEL_PATH = os.path.join(parent_dir, 'Output', 'best_model.pkl')
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Không tìm thấy file mô hình tại: {MODEL_PATH}")

with open(MODEL_PATH, 'rb') as f:
    saved_data = pickle.load(f)

# Danh sách các đặc trưng (features) đã được huấn luyện
features = saved_data['features']

# Tách biệt các danh mục lựa chọn (Quận, Loại hình, Pháp lý)
districts = []
house_types = []
legals = []

for feat in features:
    if ' x ' not in feat:
        if feat.startswith('Quận_'):
            districts.append(feat.replace('Quận_', ''))
        elif feat.startswith('Loại hình nhà ở_'):
            house_types.append(feat.replace('Loại hình nhà ở_', ''))
        elif feat.startswith('Giấy tờ pháp lý_'):
            legals.append(feat.replace('Giấy tờ pháp lý_', ''))

districts = sorted(list(set(districts)))
house_types = sorted(list(set(house_types)))
legals = sorted(list(set(legals)))

# Đọc bảng so sánh hiệu năng các pipeline để hiển thị ở trang Analytics
# File csv: output/model_metrics.csv
metrics_df = None
METRICS_PATH = os.path.join(parent_dir, 'Output', 'model_metrics.csv')
if os.path.exists(METRICS_PATH):
    try:
        metrics_df = pd.read_csv(METRICS_PATH)
    except Exception as e:
        print(f"Cảnh báo: Không thể đọc file metrics: {e}")

DATA_PATH = os.path.join(parent_dir, 'Datasets', 'data_clean.csv')
BEST_MODEL_INFO_PATH = os.path.join(parent_dir, 'Output', 'best_model_info.json')

def load_total_listings():
    if not os.path.exists(DATA_PATH):
        return 0
    try:
        return int(pd.read_csv(DATA_PATH, usecols=[0]).shape[0])
    except Exception as e:
        print(f"Canh bao: Khong the doc file data_clean.csv: {e}")
        return 0

def load_best_model_info():
    if not os.path.exists(BEST_MODEL_INFO_PATH):
        return {}
    try:
        with open(BEST_MODEL_INFO_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Canh bao: Khong the doc file best_model_info.json: {e}")
        return {}

def format_metric(value, digits=4):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return value

def get_home_stats():
    best_info = load_best_model_info()
    best_r2_metrics = best_info.get('best_r2_rmse_metrics', {})
    best_mae_metrics = best_info.get('best_mae_mape_metrics', {})

    if metrics_df is not None and not metrics_df.empty:
        best_r2 = metrics_df['R2'].max()
        best_mae = metrics_df['MAE'].min()
    else:
        best_r2 = best_r2_metrics.get('R2', 0)
        best_mae = best_mae_metrics.get('MAE', 0)

    return {
        'total_listings': load_total_listings(),
        'best_r2': format_metric(best_r2),
        'best_mae': format_metric(best_mae),
        'best_r2_pipeline': best_info.get('best_r2_rmse_pipeline', 'N/A'),
        'best_mae_pipeline': best_info.get('best_mae_mape_pipeline', 'N/A')
    }

def get_analytics_rows():
    if metrics_df is None or metrics_df.empty:
        return []

    df = metrics_df.copy()
    metric_columns = ['R2', 'MAE', 'RMSE', 'MAPE (%)', 'MedAE', 'Mean Bias', 'Median Residual', 'Adjusted R2']
    for col in metric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    best_indexes = {
        'R2': df['R2'].idxmax() if 'R2' in df else None,
        'MAE': df['MAE'].idxmin() if 'MAE' in df else None,
        'RMSE': df['RMSE'].idxmin() if 'RMSE' in df else None,
        'MAPE (%)': df['MAPE (%)'].idxmin() if 'MAPE (%)' in df else None,
        'Mean Bias': df['Mean Bias'].abs().idxmin() if 'Mean Bias' in df else None,
        'Adjusted R2': df['Adjusted R2'].idxmax() if 'Adjusted R2' in df else None
    }

    rows = []
    for idx, row in df.iterrows():
        item = row.to_dict()
        best_metrics = [metric for metric, best_idx in best_indexes.items() if best_idx == idx]
        item['best_metrics'] = best_metrics
        item['is_best_row'] = bool(best_metrics)
        item['r2_display'] = format_metric(item.get('R2'))
        item['mae_display'] = format_metric(item.get('MAE'))
        item['rmse_display'] = format_metric(item.get('RMSE'))
        item['mape_display'] = f"{format_metric(item.get('MAPE (%)'), 2)}%"
        item['bias_display'] = format_metric(item.get('Mean Bias'))
        rows.append(item)

    return rows

def format_price(ty_vnd):
    """
    Định dạng số tỷ đồng sang chuỗi đẹp dễ đọc.
    Ví dụ: 4.52 tỷ đồng -> 4 tỷ 520 triệu VNĐ.
    """
    if ty_vnd < 1:
        trieu = int(round(ty_vnd * 1000))
        return f"{trieu} triệu VNĐ"
    
    ty_nguyen = int(ty_vnd)
    le_trieu = int(round((ty_vnd - ty_nguyen) * 1000))
    if le_trieu > 0:
        return f"{ty_nguyen} tỷ {le_trieu} triệu VNĐ"
    return f"{ty_nguyen} tỷ VNĐ"

@app.route('/')
def home():
    stats = get_home_stats()
    return render_template('index.html', stats=stats)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            data = request.get_json()
            area = float(data.get('area', 50.0))
            bedrooms = float(data.get('bedrooms', 3.0))
            district = data.get('district', districts[0])
            house_type = data.get('house_type', house_types[0])
            legal = data.get('legal', legals[0])
            use_r2 = data.get('mode', 'mae') == 'r2'

            # 1. Tái tạo dòng dữ liệu với đầy đủ đặc trưng
            input_df = reconstruct_features_for_row(area, bedrooms, district, house_type, legal, features)
            
            # 2. Chọn gói mô hình tương ứng
            model_pkg = saved_data['best_r2_rmse'] if use_r2 else saved_data['best_mae_mape']
            
            # 3. Thực hiện dự báo qua pipeline
            price_ty = float(predict_with_packaged_model(model_pkg, input_df))
            
            return jsonify({
                'success': True,
                'price_ty': round(price_ty, 4),
                'formatted_price': format_price(price_ty),
                'model_used': model_pkg['model_name']
            })
        except Exception as e:
            return jsonify({
                'success': False,
                'error': str(e)
            })
            
    # GET: hiển thị trang nhập liệu
    return render_template('predict.html', districts=districts, house_types=house_types, legals=legals)

@app.route('/analytics')
def analytics():
    table_data = get_analytics_rows()
    return render_template('analytics.html', table_data=table_data)

@app.route('/output_images/<filename>')
def get_output_image(filename):
    # Route phục vụ các ảnh biểu đồ từ thư mục Output/ của dự án
    return send_from_directory(os.path.join(parent_dir, 'Output'), filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

