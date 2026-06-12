import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone

def calculate_extended_metrics(y_true, y_pred, n_features=None):
    """
    Tính toán các chỉ số đánh giá sai số và hồi quy mở rộng, bao gồm cả R2 hiệu chỉnh nếu n_features được truyền vào.
    """
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 0.01, None))) * 100
    medae = median_absolute_error(y_true, y_pred)
    residuals = y_true - y_pred
    mean_bias = np.mean(residuals)
    median_residual = np.median(residuals)
    
    metrics = {
        'R2': r2,
        'MAE': mae,
        'RMSE': rmse,
        'MAPE (%)': mape,
        'MedAE': medae,
        'Mean Bias': mean_bias,
        'Median Residual': median_residual
    }
    
    if n_features is not None:
        n = len(y_true)
        if n > n_features + 1:
            metrics['Adjusted R2'] = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
        else:
            metrics['Adjusted R2'] = r2
            
    return metrics


def analyze_stability(X, y, preprocessor, base_estimator, target_mode_mae, seeds, output_dir):
    """
    Phần 6: Đánh giá độ ổn định qua nhiều random seeds khác nhau.
    """
    print("\n=========================================================")
    print(" PHẦN 6: PHÂN TÍCH ĐỘ ỔN ĐỊNH BẰNG NHIỀU RANDOM SEEDS")
    print("=========================================================")
    
    seed_results = []
    for seed in seeds:
        X_tr_val, X_te, y_tr_val, y_te = train_test_split(X, y, test_size=0.15, random_state=seed)
        pipe_seed = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', clone(base_estimator))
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
    stability_csv_path = os.path.join(output_dir, 'model_stability_by_seed.csv')
    seed_results_df.to_csv(stability_csv_path, index=False)
    print(f"Đã lưu bảng phân tích độ ổn định vào {stability_csv_path}")
    print(seed_results_df.to_string(index=False))
    
    print("\nTHỐNG KÊ ĐỘ ỔN ĐỊNH QUA CÁC SEEDS:")
    for col in ['R2', 'MAE', 'RMSE', 'MAPE (%)']:
        print(f" - {col:<10}: Mean = {seed_results_df[col].mean():.4f} | Std = {seed_results_df[col].std():.4f}")
        
    return seed_results_df


def perform_error_analysis(y_test, chosen_predictions, X_test, output_dir):
    """
    Phần 7: Tạo các bảng thống kê phân tích lỗi chi tiết theo phân khúc giá, diện tích và quận/huyện.
    """
    print("\n=========================================================")
    print(" PHẦN 7: BÁO CÁO PHÂN TÍCH LỖI CHI TIẾT (ERROR ANALYSIS)")
    print("=========================================================")
    
    # 1. Phân tích lỗi theo Phân khúc giá nhà thực tế
    q33_test = np.percentile(y_test, 33.3)
    q66_test = np.percentile(y_test, 66.7)

    def categorize_price(price):
        if price < q33_test: return f"Thấp (< {q33_test:.2f} tỷ)"
        elif price <= q66_test: return f"Trung bình ({q33_test:.2f} - {q66_test:.2f} tỷ)"
        return f"Cao (> {q66_test:.2f} tỷ)"

    test_price_cats = y_test.apply(categorize_price)
    error_price_records = []
    
    # Thứ tự mong muốn hiển thị
    price_order = [f"Thấp (< {q33_test:.2f} tỷ)", f"Trung bình ({q33_test:.2f} - {q66_test:.2f} tỷ)", f"Cao (> {q66_test:.2f} tỷ)"]
    
    for cat in price_order:
        mask = (test_price_cats == cat)
        if mask.sum() == 0:
            continue
        n_samples = mask.sum()
        metrics_cat = calculate_extended_metrics(y_test[mask], chosen_predictions[mask])
        error_price_records.append({
            'Phân khúc': cat, 'Số mẫu': n_samples, 'MAE': metrics_cat['MAE'], 'MAPE (%)': metrics_cat['MAPE (%)'],
            'RMSE': metrics_cat['RMSE'], 'Median residual': metrics_cat['Median Residual'], 'Mean residual': metrics_cat['Mean Bias']
        })
    error_price_df = pd.DataFrame(error_price_records)
    error_price_df.to_csv(os.path.join(output_dir, 'error_by_price_segment.csv'), index=False)

    # 2. Phân tích lỗi theo Quận/Huyện
    district_cols = [c for c in X_test.columns if c.startswith('Quận_') or c.startswith('Quận_Huyện ')]
    test_districts = X_test[district_cols].idxmax(axis=1).str.replace('Quận_', '')

    error_dist_records = []
    for dist in sorted(test_districts.unique()):
        mask = (test_districts == dist)
        n_samples = mask.sum()
        label = dist + (" (ít mẫu, chỉ tham khảo)" if n_samples < 30 else "")
        metrics_dist = calculate_extended_metrics(y_test[mask], chosen_predictions[mask])
        error_dist_records.append({
            'Quận/Huyện': label, 'Số mẫu Test': n_samples, 'MAE': metrics_dist['MAE'], 'MAPE (%)': metrics_dist['MAPE (%)'],
            'RMSE': metrics_dist['RMSE'], 'Median residual': metrics_dist['Median Residual'], 'Mean residual': metrics_dist['Mean Bias']
        })
    error_dist_df = pd.DataFrame(error_dist_records)
    error_dist_df.to_csv(os.path.join(output_dir, 'error_by_district.csv'), index=False)

    # 3. Phân tích lỗi theo Diện tích
    def categorize_area(area):
        if area < 30: return "<30m²"
        elif area < 40: return "30-40m²"
        elif area < 50: return "40-50m²"
        elif area < 70: return "50-70m²"
        return ">=70m²"

    test_area_cats = X_test['Diện tích'].apply(categorize_area)
    error_area_records = []
    area_order = ["<30m²", "30-40m²", "40-50m²", "50-70m²", ">=70m²"]
    for cat in area_order:
        mask = (test_area_cats == cat)
        if mask.sum() == 0:
            continue
        n_samples = mask.sum()
        metrics_area = calculate_extended_metrics(y_test[mask], chosen_predictions[mask])
        error_area_records.append({
            'Nhóm diện tích': cat, 'Số mẫu': n_samples, 'MAE': metrics_area['MAE'], 'MAPE (%)': metrics_area['MAPE (%)'], 'Median residual': metrics_area['Median Residual']
        })
    error_area_df = pd.DataFrame(error_area_records)
    error_area_df.to_csv(os.path.join(output_dir, 'error_by_area_group.csv'), index=False)

    return error_price_df, error_dist_df, error_area_df, test_price_cats, test_districts, test_area_cats, price_order


def generate_all_plots(
    y_test, chosen_predictions, residuals_final, area_series, val_absolute_errors,
    test_price_cats, test_districts, test_area_cats, price_order, output_dir
):
    """
    Phần 8: Xuất bản đầy đủ các biểu đồ sai số chuyên sâu.
    """
    print("\n=========================================================")
    print(" PHẦN 8: XUẤT CÁC BIỂU ĐỒ CHUYÊN SÂU NÂNG CAO")
    print("=========================================================")
    
    sns.set_theme(style="whitegrid")
    lims = [min(y_test.min(), chosen_predictions.min()), max(y_test.max(), chosen_predictions.max())]

    plot_model_comparison(val_absolute_errors, os.path.join(output_dir, 'model_comparison_boxplot.png'))
    plot_evaluation_plots(y_test, chosen_predictions, residuals_final, area_series, os.path.join(output_dir, 'evaluation_plots.png'))
    plot_residual_analysis(test_price_cats, test_districts, residuals_final, price_order, os.path.join(output_dir, 'residual_analysis.png'))
    plot_individual_charts(y_test, chosen_predictions, residuals_final, test_price_cats, test_districts, test_area_cats, price_order, lims, output_dir)
    
    print("Đã xuất đầy đủ 9 biểu đồ trực quan hóa sai số chuyên sâu vào thư mục Output.")


def save_feature_importance(best_mae_pkg, X, output_dir):
    """
    Phần 9: Trích xuất độ quan trọng của đặc trưng (Feature Importance).
    """
    print("\n=========================================================")
    print(" PHẦN 9: TÍNH ĐỘ QUAN TRỌNG CỦA ĐẶC TRƯNG VÀ LƯU KẾT QUẢ")
    print("=========================================================")
    
    pipeline_to_inspect = None
    if 'pipeline' in best_mae_pkg:
        pipeline_to_inspect = best_mae_pkg['pipeline']
    elif 'pipe_base' in best_mae_pkg:
        pipeline_to_inspect = best_mae_pkg['pipe_base']
    elif 'stack_models' in best_mae_pkg and 'LightGBM' in best_mae_pkg['stack_models']:
        pipeline_to_inspect = best_mae_pkg['stack_models']['LightGBM']

    if pipeline_to_inspect is not None and hasattr(pipeline_to_inspect.named_steps['regressor'], 'feature_importances_'):
        importances = pipeline_to_inspect.named_steps['regressor'].feature_importances_
        plot_feature_importance(importances, list(X.columns), os.path.join(output_dir, 'feature_importance.png'))
        pd.DataFrame({'Feature': list(X.columns), 'Importance': importances}).sort_values(by='Importance', ascending=False).to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False)
        print("Đã lưu bảng và biểu đồ độ quan trọng đặc trưng.")
    else:
        pd.DataFrame({'Feature': ['Feature Importance not supported for this model'], 'Importance': [0.0]}).to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False)
        print("Mô hình không hỗ trợ feature importances (hoặc là ensemble loại khác). Đã tạo tệp rỗng giữ chỗ.")


# --- Các hàm vẽ biểu đồ phụ trợ ---

def plot_model_comparison(val_absolute_errors, save_path):
    plt.figure(figsize=(12, 6))
    error_comp_df = pd.DataFrame(val_absolute_errors)
    sns.boxplot(data=error_comp_df, orient='h', palette='Set2')
    plt.title('So sánh phân phối sai số tuyệt đối của các mô hình (Validation Set)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
    plt.xlabel('Sai số tuyệt đối (Tỷ đồng)', fontsize=10)
    plt.ylabel('Mô hình', fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_evaluation_plots(y_test, chosen_predictions, residuals_final, area_series, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Scatter Actual vs Predicted
    sns.scatterplot(x=y_test, y=chosen_predictions, alpha=0.4, color='#1f77b4', ax=axes[0, 0])
    lims = [min(y_test.min(), chosen_predictions.min()), max(y_test.max(), chosen_predictions.max())]
    axes[0, 0].plot(lims, lims, 'r--', alpha=0.75, zorder=3, label='Y_true = Y_pred')
    axes[0, 0].set_title('So sánh Thực tế vs Dự đoán (Test Set)', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Thực tế (Tỷ đồng)', fontsize=10)
    axes[0, 0].set_ylabel('Dự đoán (Tỷ đồng)', fontsize=10)
    axes[0, 0].legend()
    
    # Boxplot of residuals
    sns.boxplot(y=residuals_final, color='#ff7f0e', width=0.4, ax=axes[0, 1])
    axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=1.5)
    axes[0, 1].set_title('Phân phối Sai số Dự đoán (Residuals)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Sai số (Thực tế - Dự đoán)', fontsize=10)
    
    # Histogram of residuals
    sns.histplot(residuals_final, kde=True, color='green', bins=50, ax=axes[1, 0])
    axes[1, 0].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[1, 0].set_title('Phân phối Tần suất Sai số (Residual Histogram)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Sai số (Thực tế - Dự đoán)', fontsize=10)
    axes[1, 0].set_ylabel('Tần suất', fontsize=10)
    
    # Scatter residuals vs area
    sns.scatterplot(x=area_series, y=residuals_final, alpha=0.3, color='purple', ax=axes[1, 1])
    axes[1, 1].axhline(0, color='red', linestyle='--', linewidth=1.5)
    axes[1, 1].set_title('Sai số theo Diện tích\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Diện tích (m²)', fontsize=10)
    axes[1, 1].set_ylabel('Sai số (Thực tế - Dự đoán)', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_residual_analysis(test_price_cats, test_districts, residuals_final, order, save_path):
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
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_individual_charts(y_test, chosen_predictions, residuals_final, test_price_cats, test_districts, test_area_cats, order, lims, save_dir):
    # 4. error_by_price_segment.png
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=test_price_cats, y=residuals_final, order=order, palette='Set3')
    plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
    plt.title('Sai số theo phân khúc giá (Residual = Actual - Predicted)', fontsize=12, fontweight='bold')
    plt.xlabel('Phân khúc giá nhà thực tế', fontsize=10)
    plt.ylabel('Sai số (Tỷ đồng)', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_by_price_segment.png'), dpi=300)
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
    plt.savefig(os.path.join(save_dir, 'error_by_district.png'), dpi=300)
    plt.close()
    
    # 6. error_by_area_group.png
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=test_area_cats, y=residuals_final, order=sorted(test_area_cats.unique()), palette='pastel')
    plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
    plt.title('Sai số theo nhóm diện tích (Residual = Actual - Predicted)', fontsize=12, fontweight='bold')
    plt.xlabel('Nhóm diện tích', fontsize=10)
    plt.ylabel('Sai số (Tỷ đồng)', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_by_area_group.png'), dpi=300)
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
    plt.savefig(os.path.join(save_dir, 'actual_vs_predicted_best_model.png'), dpi=300)
    plt.close()
    
    # 8. residual_histogram_best_model.png
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals_final, kde=True, color='green', bins=50)
    plt.axvline(0, color='red', linestyle='--', linewidth=1.5)
    plt.title('Phân phối tần suất sai số (Residual Histogram)\nResidual = Actual - Predicted', fontsize=12, fontweight='bold')
    plt.xlabel('Sai số (Thực tế - Dự đoán) - Tỷ đồng', fontsize=10)
    plt.ylabel('Số lượng mẫu', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'residual_histogram_best_model.png'), dpi=300)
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
    plt.savefig(os.path.join(save_dir, 'calibration_by_price_segment.png'), dpi=300)
    plt.close()


def plot_feature_importance(importances, features_list, save_path):
    feat_imp_df = pd.DataFrame({'Feature': features_list, 'Importance': importances})
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(20)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
    plt.title('Top 20 đặc trưng quan trọng nhất của mô hình tối ưu', fontsize=14, fontweight='bold')
    plt.xlabel('Độ quan trọng', fontsize=12)
    plt.ylabel('Đặc trưng', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_base_model_metrics(comparison_df, best_target_mode, output_dir):
    """
    Vẽ các biểu đồ cột so sánh các mô hình cơ sở dựa trên cấu hình target tốt nhất của chúng.
    Trục hoành là tên các mô hình, trục tung là giá trị của các chỉ số: MAE, RMSE, MAPE (%).
    """
    best_rows = []
    for model_name, target_mode in best_target_mode.items():
        target_str = target_mode.capitalize()
        row = comparison_df[(comparison_df['Model'] == model_name) & (comparison_df['Target'] == target_str)]
        if not row.empty:
            best_rows.append(row)
            
    if not best_rows:
        return
        
    best_df = pd.concat(best_rows).reset_index(drop=True)
    
    metrics = ['MAE', 'RMSE', 'MAPE (%)']
    sns.set_theme(style="whitegrid")
    
    for metric in metrics:
        if metric not in best_df.columns:
            continue
            
        plt.figure(figsize=(10, 6))
        colors = sns.color_palette("Set2", len(best_df))
        
        # Vẽ biểu đồ cột đứng (trục hoành là Model)
        ax = sns.barplot(
            x='Model',
            y=metric,
            data=best_df,
            hue='Model',
            palette=colors,
            legend=False
        )
        
        # Thêm nhãn giá trị trên đầu mỗi cột
        for p in ax.patches:
            height = p.get_height()
            if not np.isnan(height):
                if metric == 'MAPE (%)':
                    label_text = f"{height:.2f}%"
                elif metric == 'R2':
                    label_text = f"{height:.4f}"
                else:
                    label_text = f"{height:.4f} tỷ"
                
                # Căn chỉnh nhãn trên đầu cột
                ax.annotate(
                    label_text,
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center',
                    va='bottom',
                    xytext=(0, 3),
                    textcoords='offset points',
                    fontsize=9,
                    fontweight='bold'
                )
                
        # Tiêu đề và nhãn trục
        plt.title(f'So sánh chỉ số {metric} giữa các mô hình cơ sở\n(Validation Set - Cấu hình Target tối ưu)', fontsize=12, fontweight='bold')
        plt.xlabel('Mô hình', fontsize=10)
        plt.ylabel(metric, fontsize=10)
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        
        # Tên file ảnh đầu ra
        filename = f"base_comparison_{metric.replace(' (%)', '').replace(' ', '_').lower()}.png"
        save_path = os.path.join(output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Đã lưu biểu đồ so sánh mô hình cơ sở ({metric}) vào: {save_path}")


def plot_base_model_r2_comparison(comparison_df, best_target_mode, output_dir):
    """
    Vẽ biểu đồ cột so sánh R2 và Adjusted R2 side-by-side cho các mô hình cơ sở.
    """
    best_rows = []
    for model_name, target_mode in best_target_mode.items():
        target_str = target_mode.capitalize()
        row = comparison_df[(comparison_df['Model'] == model_name) & (comparison_df['Target'] == target_str)]
        if not row.empty:
            best_rows.append(row)
            
    if not best_rows:
        return
        
    best_df = pd.concat(best_rows).reset_index(drop=True)
    
    # Lọc ra các cột cần thiết và chuyển về dạng long-format (melt) để vẽ cột đôi
    r2_df = best_df[['Model', 'R2', 'Adjusted R2']]
    r2_melted = r2_df.melt(id_vars='Model', var_name='Loại R2', value_name='Giá trị')
    
    plt.figure(figsize=(10, 6))
    
    # Vẽ biểu đồ cột nhóm (grouped bar chart)
    ax = sns.barplot(
        x='Model',
        y='Giá trị',
        hue='Loại R2',
        data=r2_melted,
        palette='Set1'
    )
    
    # Thêm nhãn giá trị trên đầu mỗi cột
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height):
            ax.annotate(
                f"{height:.4f}",
                (p.get_x() + p.get_width() / 2., height),
                ha='center',
                va='bottom',
                xytext=(0, 3),
                textcoords='offset points',
                fontsize=8,
                fontweight='bold'
            )
            
    plt.title('So sánh R2 và R2 Hiệu chỉnh (Adjusted R2) giữa các mô hình cơ sở\n(Validation Set - Cấu hình Target tối ưu)', fontsize=12, fontweight='bold')
    plt.xlabel('Mô hình', fontsize=10)
    plt.ylabel('Giá trị', fontsize=10)
    plt.xticks(rotation=15, ha='right')
    plt.ylim(0, max(best_df['R2'].max() * 1.15, 1.0 if best_df['R2'].max() > 0.8 else 0.7))
    plt.legend(title='Loại R2', loc='lower right')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'base_comparison_r2_adjusted.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ so sánh R2 kép vào: {save_path}")


