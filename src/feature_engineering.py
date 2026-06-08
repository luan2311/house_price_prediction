import numpy as np
import pandas as pd

def perform_advanced_feature_engineering(data):
    """
    Hàm sinh thêm đặc trưng nâng cao cho tập dữ liệu DataFrame.
    """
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

def reconstruct_features_for_row(area, bedrooms, district, house_type, legal, features_list):
    """
    Tái tạo chính xác các bước Feature Engineering trên 1 dòng dữ liệu nhập vào
    cho demo_predict.py, khớp hoàn toàn với các cột features đã huấn luyện.
    """
    # Khởi tạo từ điển chứa toàn bộ features với giá trị 0
    input_dict = {feat: 0.0 for feat in features_list}
    
    # 1. Gán các đặc trưng liên tục gốc
    area_val = float(area)
    bedrooms_val = float(bedrooms)
    input_dict['Diện tích'] = area_val
    input_dict['Số phòng ngủ'] = bedrooms_val
    
    # 2. Dien_tich_moi_phong
    beds_safe = bedrooms_val if bedrooms_val > 0 else 1.0
    input_dict['Dien_tich_moi_phong'] = area_val / beds_safe
    
    # 3. log_dien_tich & sqrt_dien_tich
    log_area = np.log1p(area_val)
    input_dict['log_dien_tich'] = log_area
    input_dict['sqrt_dien_tich'] = np.sqrt(area_val)
    
    # 4. Nhóm diện tích nâng cao
    input_dict['Nhóm diện tích_<30'] = 1.0 if area_val < 30 else 0.0
    input_dict['Nhóm diện tích_30-40'] = 1.0 if 30 <= area_val < 40 else 0.0
    input_dict['Nhóm diện tích_40-50'] = 1.0 if 40 <= area_val < 50 else 0.0
    input_dict['Nhóm diện tích_50-70'] = 1.0 if 50 <= area_val < 70 else 0.0
    input_dict['Nhóm diện tích_>70'] = 1.0 if area_val >= 70 else 0.0
    
    # 5. Nhóm số phòng ngủ nâng cao
    input_dict['Nhóm phòng ngủ_1'] = 1.0 if bedrooms_val == 1 else 0.0
    input_dict['Nhóm phòng ngủ_2'] = 1.0 if bedrooms_val == 2 else 0.0
    input_dict['Nhóm phòng ngủ_3'] = 1.0 if bedrooms_val == 3 else 0.0
    input_dict['Nhóm phòng ngủ_4+'] = 1.0 if bedrooms_val >= 4 else 0.0
    
    # 6. Thiết lập biến One-Hot
    dist_col = f"Quận_{district}"
    type_col = f"Loại hình nhà ở_{house_type}"
    legal_col = f"Giấy tờ pháp lý_{legal}"
    
    if dist_col in input_dict:
        input_dict[dist_col] = 1.0
    if type_col in input_dict:
        input_dict[type_col] = 1.0
    if legal_col in input_dict:
        input_dict[legal_col] = 1.0
        
    # 7. Thiết lập các Interaction Features
    int_dist_col = f"Diện tích x {dist_col}"
    if int_dist_col in input_dict:
        input_dict[int_dist_col] = area_val
        
    int_log_dist_col = f"log_dien_tich x {dist_col}"
    if int_log_dist_col in input_dict:
        input_dict[int_log_dist_col] = log_area
        
    int_type_dist_col = f"{type_col} x {dist_col}"
    if int_type_dist_col in input_dict:
        input_dict[int_type_dist_col] = 1.0
        
    int_legal_dist_col = f"{legal_col} x {dist_col}"
    if int_legal_dist_col in input_dict:
        input_dict[int_legal_dist_col] = 1.0
        
    int_beds_type_col = f"Số phòng ngủ x {type_col}"
    if int_beds_type_col in input_dict:
        input_dict[int_beds_type_col] = bedrooms_val
        
    # Chuyển đổi thành DataFrame với đúng thứ tự cột khi train
    input_df = pd.DataFrame([input_dict])[features_list]
    return input_df
