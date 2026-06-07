import os
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Reconfigure stdout to support Vietnamese text in terminal output
sys.stdout.reconfigure(encoding='utf-8')

# Ensure Output folder exists
output_dir = 'Output'
os.makedirs(output_dir, exist_ok=True)

print("=== BƯỚC 1: ĐỌC DỮ LIỆU SẠCH ===")
data_path = os.path.join(output_dir, 'data_clean.csv')
if not os.path.exists(data_path):
    # Fallback to current directory if not in Output
    data_path = 'data_clean.csv'

df = pd.read_csv(data_path)
print(f"Kích thước bộ dữ liệu: {df.shape[0]} dòng, {df.shape[1]} cột")

# Xác định Target và Features
target_col = 'Tong_gia_ty'
X = df.drop(columns=[target_col])
y = df[target_col]

features = list(X.columns)
print(f"Tổng số features đầu vào: {len(features)}")
print(f"Biến mục tiêu: {target_col}")

print("\n=== BƯỚC 2: PHÂN CHIA DỮ LIỆU (TRAIN / VAL / TEST) ===")
# Chia 70% Train, 15% Validation, 15% Test
# Trước hết chia 85% Train+Val và 15% Test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42
)
# Chia 85% Train+Val thành Train (70% tổng) và Val (15% tổng)
# Tỉ lệ val trong train_val là 15 / 85 ≈ 0.1765
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=15/85, random_state=42
)

print(f"Kích thước tập huấn luyện (Train) : {X_train.shape[0]} dòng ({X_train.shape[0]/df.shape[0]*100:.1f}%)")
print(f"Kích thước tập kiểm định (Val)   : {X_val.shape[0]} dòng ({X_val.shape[0]/df.shape[0]*100:.1f}%)")
print(f"Kích thước tập đánh giá (Test)    : {X_test.shape[0]} dòng ({X_test.shape[0]/df.shape[0]*100:.1f}%)")

print("\n=== BƯỚC 3: THIẾT LẬP PIPELINE TIỀN XỬ LÝ ===")
# Scale 2 cột số: 'Diện tích' và 'Số phòng ngủ'
num_cols = ['Diện tích', 'Số phòng ngủ']
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols)
    ],
    remainder='passthrough' # giữ nguyên các cột dummy (0/1)
)

print("\n=== BƯỚC 4: HUẤN LUYỆN VÀ ĐÁNH GIÁ CÁC MÔ HÌNH HỒI QUY ===")

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1),
    'Gradient Boosting (Hist)': HistGradientBoostingRegressor(max_iter=100, max_depth=8, random_state=42)
}

results = []
trained_pipelines = {}

def calculate_mape(y_true, y_pred):
    # Tránh chia cho 0 bằng cách lọc hoặc thêm epsilon
    return np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 0.01, None))) * 100

for name, model in models.items():
    print(f"Đang huấn luyện {name}...")
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])
    
    # Train
    pipeline.fit(X_train, y_train)
    trained_pipelines[name] = pipeline
    
    # Predict on Val
    y_pred_val = pipeline.predict(X_val)
    
    # Metrics
    r2 = r2_score(y_val, y_pred_val)
    mae = mean_absolute_error(y_val, y_pred_val)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    mape = calculate_mape(y_val, y_pred_val)
    
    results.append({
        'Model': name,
        'Val R2': r2,
        'Val MAE': mae,
        'Val RMSE': rmse,
        'Val MAPE (%)': mape
    })

results_df = pd.DataFrame(results)
print("\nKẾT QUẢ ĐÁNH GIÁ TRÊN TẬP VALIDATION:")
print(results_df.to_string(index=False))

# Lựa chọn mô hình tốt nhất dựa trên R2 trên tập Validation
best_model_name = results_df.sort_values(by='Val R2', ascending=False).iloc[0]['Model']
print(f"\nMô hình tốt nhất được chọn: {best_model_name}")
best_pipeline = trained_pipelines[best_model_name]

print("\n=== BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH TỐT NHẤT TRÊN TẬP TEST ===")
y_pred_test = best_pipeline.predict(X_test)
test_r2 = r2_score(y_test, y_pred_test)
test_mae = mean_absolute_error(y_test, y_pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_mape = calculate_mape(y_test, y_pred_test)

print(f"KẾT QUẢ TRÊN TẬP KIỂM THỬ (TEST SET) CỦA {best_model_name}:")
print(f" - R-squared (R2)            : {test_r2:.4f}")
print(f" - Mean Absolute Error (MAE) : {test_mae:.4f} tỷ đồng")
print(f" - Root Mean Squared (RMSE)  : {test_rmse:.4f} tỷ đồng")
print(f" - Mean Absolute % Error (MAPE): {test_mape:.2f}%")

# Lưu mô hình và danh sách feature
model_save_path = os.path.join(output_dir, 'best_model.pkl')
with open(model_save_path, 'wb') as f:
    pickle.dump({
        'pipeline': best_pipeline,
        'features': features,
        'model_name': best_model_name
    }, f)
print(f"\nĐã lưu mô hình tốt nhất vào: {model_save_path}")

print("\n=== BƯỚC 6: VẼ BIỂU ĐỒ BOXPLOT VÀ TRỰC QUAN HÓA SAI SỐ ===")
# Tính sai số (residuals)
residuals = y_test - y_pred_test
# Phần trăm sai số tuyệt đối (Absolute Percentage Error)
ape = np.abs(residuals / np.clip(y_test, 0.01, None)) * 100

# Tạo hình ảnh trực quan hóa
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.set_theme(style="whitegrid")

# Biểu đồ 1: Boxplot phân phối sai số dự đoán (Residuals)
sns.boxplot(y=residuals, ax=axes[0], color='#ff7f0e', width=0.4)
axes[0].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[0].set_title(f'Phân phối Sai số Dự đoán (Residuals)\nMô hình: {best_model_name}', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Sai số (Thực tế - Dự đoán) - Tỷ đồng', fontsize=10)
axes[0].set_xlabel('Tập dữ liệu Test', fontsize=10)

# Thêm ghi chú thống kê cho boxplot sai số
q1 = np.percentile(residuals, 25)
median = np.median(residuals)
q3 = np.percentile(residuals, 75)
iqr = q3 - q1
axes[0].text(0.1, median, f'Median: {median:.2f}', color='blue', fontweight='bold')
axes[0].text(0.1, q1, f'Q1: {q1:.2f}', color='black')
axes[0].text(0.1, q3, f'Q3: {q3:.2f}', color='black')

# Biểu đồ 2: So sánh giá trị Thực tế vs Dự đoán (Scatter Plot)
sns.scatterplot(x=y_test, y=y_pred_test, alpha=0.4, ax=axes[1], color='#1f77b4')
# Vẽ đường chéo lý tưởng y = x
lims = [
    min(min(y_test), min(y_pred_test)),
    max(max(y_test), max(y_pred_test))
]
axes[1].plot(lims, lims, 'r--', alpha=0.75, zorder=3, label='Lý tưởng (Y_true = Y_pred)')
axes[1].set_title('So sánh Giá trị Thực tế vs Dự đoán', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Giá trị Thực tế (Tỷ đồng)', fontsize=10)
axes[1].set_ylabel('Giá trị Dự đoán (Tỷ đồng)', fontsize=10)
axes[1].legend()

plt.tight_layout()
plot_path = os.path.join(output_dir, 'evaluation_plots.png')
plt.savefig(plot_path, dpi=300)
print(f"Đã lưu biểu đồ đánh giá vào: {plot_path}")
plt.close()

# Vẽ thêm Boxplot cho tất cả các mô hình để so sánh sai số tuyệt đối (MAE) trên tập Val
val_errors = {}
for name, pipeline in trained_pipelines.items():
    val_errors[name] = np.abs(y_val - pipeline.predict(X_val))

error_df = pd.DataFrame(val_errors)
plt.figure(figsize=(10, 6))
sns.boxplot(data=error_df, orient='h', palette='Set2')
plt.title('So sánh Sai số Tuyệt đối của các Mô hình trên tập Validation', fontsize=14, fontweight='bold')
plt.xlabel('Sai số Tuyệt đối (Tỷ đồng)', fontsize=12)
plt.ylabel('Mô hình', fontsize=12)
plt.tight_layout()
comparison_plot_path = os.path.join(output_dir, 'model_comparison_boxplot.png')
plt.savefig(comparison_plot_path, dpi=300)
print(f"Đã lưu biểu đồ so sánh mô hình vào: {comparison_plot_path}")
plt.close()

print("\nHOÀN THÀNH QUÁ TRÌNH HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH!")
