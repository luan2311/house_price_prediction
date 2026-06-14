import os
import sys
import pickle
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
    # Trang chủ giới thiệu đề tài và các thông số tổng quan
    stats = {
        'total_listings': 6578,  # Số dòng dữ liệu thực tế sau làm sạch (lấy ước tính từ báo cáo)
        'best_r2': 0.5434,
        'best_mae': 0.6936
    }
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
    # Trang trưng bày biểu đồ phân tích và bảng số liệu so sánh
    table_data = []
    if metrics_df is not None:
        table_data = metrics_df.to_dict(orient='records')
        
    return render_template('analytics.html', table_data=table_data)

@app.route('/output_images/<filename>')
def get_output_image(filename):
    # Route phục vụ các ảnh biểu đồ từ thư mục Output/ của dự án
    return send_from_directory(os.path.join(parent_dir, 'Output'), filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
