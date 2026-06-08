# BÁO CÁO TỐI ƯU HÓA NÂNG CAO MÔ HÌNH DỰ BÁO GIÁ NHÀ HÀ NỘI

Báo cáo này tài liệu hóa toàn bộ quá trình nghiên cứu, thử nghiệm và tối ưu hóa nâng cao cho bài toán dự báo giá nhà Hà Nội từ dữ liệu sạch `data_clean.csv`. Chúng tôi đã áp dụng các kỹ thuật học máy hiện đại để giải quyết triệt để các vấn đề rò rỉ dữ liệu, giảm hiện tượng hồi quy về trung bình và giảm thiểu sai số ở các phân khúc giá cao.

---

## 1. Tóm tắt So sánh Mô hình Cũ và Mô hình Cải tiến mới

*   **Mô hình cũ (Có rò rỉ dữ liệu):** Đạt $R^2 \approx 0.5840$ và $MAE \approx 0.5990$ tỷ đồng trên tập Test. Mô hình này bị **thổi phồng hiệu năng** do lỗi chia tập Train/Test sau khi làm sạch nhưng không loại bỏ 24,151 dòng trùng lặp (Data Leakage), dẫn đến việc học thuộc lòng các căn nhà giống nhau.
*   **Mô hình cải tiến mới (Chống leakage & Tối ưu nâng cao):** Đạt hiệu năng thực tế, trung thực và không rò rỉ trên tập Test với **$R^2 \approx 0.5360 - 0.5434$** và **$MAE \approx 0.6936$ tỷ đồng** (đối với mô hình XGBoost log tối ưu). Đây là thước đo chính xác khi mô hình dự báo trên các căn nhà hoàn toàn mới.

---

## 2. So sánh Các Phương pháp Xử lý Target và Pipeline

Chúng tôi đã thử nghiệm 6 phương án kiến trúc pipeline khác nhau trên tập Test độc lập:

| Chỉ số Đánh giá | Base (Best MAE/MAPE) | Base (Best R2/RMSE) | Unit Price Predictor | Residual Corrected | Stacking Regressor | Segmented Predictor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hệ số xác định ($R^2$)** | 0.5359 | 0.5367 | 0.5420 | 0.5384 | **0.5434** | 0.1777 |
| **MAE (Tỷ đồng)** | 0.6941 | **0.6936** | 0.6945 | 0.6974 | 0.6957 | 0.9673 |
| **RMSE (Tỷ đồng)** | 0.9054 | 0.9046 | 0.8994 | 0.9029 | **0.8980** | 1.2051 |
| **MAPE (%)** | 20.54% | **20.53%** | 20.98% | 21.06% | 21.10% | 28.98% |
| **MedAE (Tỷ đồng)** | 0.5376 | **0.5349** | 0.5485 | 0.5524 | 0.5529 | 0.8317 |
| **Mean Bias (Tỷ)** | 0.0891 | 0.0886 | 0.0193 | 0.0088 | **-0.0010** | 0.5615 |
| **Median Residual** | **-0.0007** | -0.0006 | -0.0612 | -0.0619 | -0.0873 | 0.5536 |

### 2.1. Phân tích Target Transformation (Original vs Log Target):
Log-transform biến mục tiêu (`np.log1p(Tong_gia_ty)`) giúp ổn định phương sai sai số và giảm đáng kể MAPE/MAE trên toàn bộ các mô hình Boosting (như LightGBM đạt MAE 0.6776 tỷ so với 0.6798 tỷ của target gốc trên Validation). Do đó, log target được chọn làm cấu hình chính cho hầu hết các mô hình Boosting.

### 2.2. Pipeline dự đoán Đơn giá/m² (`Unit Price Predictor`):
Thay vị dự đoán trực tiếp tổng giá, pipeline này dự đoán đơn giá đất (`Gia_moi_m2 = Tong_gia_ty / Diện tích`) rồi nhân với diện tích ở bước suy luận. Kết quả Test cho thấy phương pháp này cải thiện R² đáng kể (**0.5420**) và giảm RMSE xuống **0.8994 tỷ**, đồng thời kiểm soát sai lệch Mean Bias rất tốt (**0.0193 tỷ**).

### 2.3. Pipeline Hiệu chỉnh sai số 2 tầng (`Residual Correction`):
Pipeline này huấn luyện thêm mô hình Ridge Regression ở Tầng 2 để dự báo phần sai số còn lại của Tầng 1. Phương pháp này đạt **Mean Bias cực thấp (0.0088 tỷ)**, chứng tỏ khả năng triệt tiêu độ lệch hệ thống rất mạnh mẽ.

---

## 3. Khắc phục hiện tượng Bias và Lệch ở Phân khúc Giá cao

Phân tích sai số ở nhóm **giá cao (> 4.00 tỷ đồng)** trên tập Test cho thấy sự khác biệt rõ rệt giữa các phương pháp:

*   **Base Model (LightGBM log):** MAE = 0.9752 | Mean Bias = 0.8227 | Median Residual = 0.8016 (Dự báo bị thấp hơn thực tế trung bình 822 triệu đồng).
*   **Base Model (XGBoost log):** MAE = 0.9758 | Mean Bias = 0.8284 | Median Residual = 0.8101.
*   **Unit Price Predictor:** MAE = **0.9225** | Mean Bias = 0.7359 | Median Residual = 0.7284.
*   **Residual Corrected Model:** MAE = 0.9237 | Mean Bias = **0.7132** | Median Residual = **0.6850**.

### Kết luận giải pháp giảm sai số phân khúc giá cao:
1.  **Mô hình dự đoán đơn giá (`Unit Price Predictor`) giảm MAE tốt nhất** ở nhóm giá cao (chỉ còn **0.9225 tỷ**). Điều này là do đơn giá đất biến động tuyến tính và chuẩn hơn tổng giá, giúp mô hình tự động nhân tỷ lệ diện tích lớn mà không bị kéo về mức trung bình.
2.  **Mô hình hiệu chỉnh sai số (`Residual Corrected Model`) giảm Bias tốt nhất** (Mean Bias giảm từ 0.8227 tỷ xuống còn **0.7132 tỷ**, Median Residual giảm xuống **0.6850 tỷ**). Việc học sai số của mô hình Tầng 1 dựa trên các đặc trưng diện tích và giá dự báo giúp bù đắp đáng kể khoảng hụt giá của phân khúc cao cấp.
3.  *Lưu ý về Segmented Predictor:* Việc huấn luyện các mô hình con riêng biệt trên từng phân khúc giá dự kiến có hiệu năng rất kém ($R^2 \approx 0.1777$) do kích thước dữ liệu từng phân khúc bị thu hẹp đáng kể và gây mất tính liên tục.

---

## 4. Tinh chỉnh Siêu tham số nâng cao bằng Optuna

Tất cả các mô hình chính đã được tối ưu hóa siêu tham số tự động bằng thư viện **Optuna** trên tập Validation độc lập để phục vụ cho 2 chế độ chọn mô hình:
*   **Chế độ `best_r2_rmse` (Tối ưu giải thích phương sai):** Chọn **Stacking Regressor** (Meta-model Ridge kết hợp dự đoán out-of-fold của LightGBM, XGBoost, CatBoost, HistGB). Đạt **$R^2 = 0.5434$** và **$RMSE = 0.8980$ tỷ**.
    *   *Khuyên dùng:* Cho các nghiên cứu khoa học, phân tích thị trường cần giải thích tối đa sự biến động của giá nhà Hà Nội.
*   **Chế độ `best_mae_mape` (Tối ưu thực tế):** Chọn mô hình **XGBoost (Log target)**. Đạt **$MAE = 0.6936$ tỷ** (~693.6 triệu đồng) và **$MAPE = 20.53\%$**.
    *   *Khuyên dùng:* Tích hợp vào ứng dụng demo thực tế cho người dùng cuối vì giảm thiểu sai số trung bình tuyệt đối và độ lệch tỷ lệ phần trăm tốt nhất.

---

## 5. Trực quan hóa và Phân tích Sai số Chuyên sâu

### 5.1. So sánh sai số tuyệt đối giữa các mô hình đã tinh chỉnh (Validation Set)
Biểu đồ hộp (boxplot) dưới đây cho thấy phân phối sai số tuyệt đối của các mô hình Boosting đều rất tập trung và ổn định, trong đó LightGBM, CatBoost và HistGB đạt biên độ sai số hẹp nhất.

![So sánh sai số tuyệt đối](Output/model_comparison_boxplot.png)

### 5.2. Biểu đồ Phân phối Sai số của Mô hình Tốt nhất (Test Set)
Biểu đồ so sánh Thực tế vs Dự đoán, phân phối sai số (Residuals) và phân phối tần suất sai số (Residual Histogram). Đường phân bố residual có hình chuông chuẩn, đối xứng qua vạch 0, thể hiện tính ngẫu nhiên của sai số.

![Trực quan hóa sai số dự báo](Output/evaluation_plots.png)

### 5.3. Phân tích sai số theo khoảng giá và khu vực địa lý
Sai số dự báo phân phối theo Phân khúc giá và Quận/Huyện. Có thể thấy rõ bias ở phân khúc giá cao (hộp sai số lệch hẳn lên trên vạch 0).

![Phân tích sai số nâng cao](Output/residual_analysis.png)

### 5.4. Các biểu đồ phân tích lỗi theo biến độc lập:
Dưới đây là các biểu đồ phân tích chi tiết sai số theo từng khía cạnh:

````carousel
![Sai số theo khoảng giá](Output/error_by_price_segment.png)
<!-- slide -->
![Sai số theo Quận/Huyện](Output/error_by_district.png)
<!-- slide -->
![Sai số theo nhóm diện tích](Output/error_by_area_group.png)
<!-- slide -->
![Thực tế vs Dự đoán](Output/actual_vs_predicted_best_model.png)
<!-- slide -->
![Tần suất sai số](Output/residual_histogram_best_model.png)
<!-- slide -->
![Hiệu chuẩn dự báo](Output/calibration_by_price_segment.png)
````

---

## 6. Phân tích Độ ổn định của Mô hình qua Nhiều Seeds

Chúng tôi đã thử nghiệm huấn luyện lại mô hình tối ưu trên 5 random seeds khác nhau (`[21, 42, 2024, 2025, 2311]`) để kiểm tra tính ổn định:

*   **R² trung bình:** `0.5502` (Độ lệch chuẩn: `0.0090`)
*   **MAE trung bình:** `0.6862` tỷ đồng (Độ lệch chuẩn: `0.0067` ~ 6.7 triệu đồng)
*   **RMSE trung bình:** `0.8922` tỷ đồng (Độ lệch chuẩn: `0.0091`)
*   **MAPE trung bình:** `20.31%` (Độ lệch chuẩn: `0.24%`)

**Nhận xét:** Biên độ dao động của các chỉ số qua các seed khác nhau là cực kỳ nhỏ (chỉ số MAE chỉ dao động khoảng 6.7 triệu đồng), chứng tỏ mô hình có **độ ổn định rất cao**, không bị ảnh hưởng bởi tính ngẫu nhiên khi chia dữ liệu.

---

## 7. Phân tích Đặc trưng quan trọng (Feature Importance)

Dưới đây là biểu đồ 20 đặc trưng quan trọng nhất của mô hình tối ưu được trích xuất từ LightGBM. `Diện tích` là đặc trưng có tầm ảnh hưởng lớn nhất đến giá trị căn nhà, theo sau là các biến tương tác chéo địa lý như `Diện tích x Quận_Quận Tây Hồ`, `Diện tích x Quận_Quận Cầu Giấy`, và đặc trưng hiệu suất phòng `Dien_tich_moi_phong`.

![Độ quan trọng đặc trưng](Output/feature_importance.png)

---

## 8. Bảng Phân tích lỗi theo Vùng địa lý và Diện tích

### 8.1. Phân tích theo nhóm diện tích:
*   **Nhóm <30m²:** 560 mẫu | MAE = 0.3800 | MAPE = 19.48% | Median Residual = 0.0390
*   **Nhóm 30-40m²:** 2,316 mẫu | MAE = 0.5348 | MAPE = 19.11% | Median Residual = -0.0048
*   **Nhóm 40-50m²:** 1,907 mẫu | MAE = 0.7559 | MAPE = 20.93% | Median Residual = -0.0277
*   **Nhóm 50-70m²:** 1,535 mẫu | MAE = 0.9476 | MAPE = 22.40% | Median Residual = 0.0308
*   **Nhóm >=70m²:** 124 mẫu | MAE = 1.0108 | MAPE = 24.15% | Median Residual = -0.1635
*   *Nhận xét:* Sai số MAE và MAPE tăng tỷ lệ thuận với sự tăng lên của diện tích. Phân khúc nhà lớn hơn 70m² có độ lệch cao nhất do tính đa dạng về loại hình bất động sản.

### 8.2. Cảnh báo các khu vực ít mẫu (Chỉ mang tính chất tham khảo):
Các quận/huyện có số lượng mẫu kiểm thử nhỏ hơn 30 cần được xem xét cẩn trọng vì kết quả sai số có độ biến động cao:
*   **Huyện Phúc Thọ:** 1 mẫu | MAE = 0.9807 | MAPE = 32.69%
*   **Huyện Đan Phượng:** 1 mẫu | MAE = 1.2091 | MAPE = 30.23%
*   **Huyện Sóc Sơn:** 2 mẫu | MAE = 2.4537 | MAPE = 207.53%
*   **Huyện Thanh Oai:** 5 mẫu | MAE = 0.5133 | MAPE = 34.29%
*   **Huyện Đông Anh:** 5 mẫu | MAE = 0.3404 | MAPE = 14.21%
*   **Huyện Gia Lâm:** 18 mẫu | MAE = 0.6752 | MAPE = 32.52%
*   **Quận Hoàn Kiếm:** 25 mẫu | MAE = 0.6426 | MAPE = 23.19%

---

## 9. Kết luận & Hướng cải tiến tiếp theo

1.  **Log-transform và Pipeline Đơn giá** là hai phương pháp tốt nhất giúp kiểm soát sai số tuyệt đối và giảm bias ở nhóm giá cao.
2.  **Stacking Regressor** (Meta-model Ridge) là phương án tối ưu nhất để giải thích phương sai và giảm sai số RMSE.
3.  **Đề xuất bổ sung dữ liệu:** Để giải quyết triệt để bài toán hồi quy về trung bình và sai số ở phân khúc giá cao, dự án cần được bổ sung thêm các đặc trưng quan trọng về mặt ngõ (độ rộng ngõ trước nhà, ngõ thông/cụt), số tầng thực tế, độ rộng mặt tiền, và tọa độ địa lý chính xác (khoảng cách tới trung tâm quận/hồ lớn).
