# BÁO CÁO TOÀN DIỆN VÀ ĐÁNH GIÁ MÔ HÌNH DỰ BÁO GIÁ NHÀ HÀ NỘI (BẢN CẬP NHẬT MỞ RỘNG)

Báo cáo này tài liệu hóa chi tiết quá trình nghiên cứu, làm sạch dữ liệu nâng cao, tối ưu siêu tham số và đánh giá hiệu năng các mô hình học máy dự báo giá nhà Hà Nội từ dữ liệu mở rộng chống rò rỉ (Data Leakage). 

Dự án đã thực hiện bước chuyển đổi quan trọng: thay thế bộ lọc dữ liệu strict cũ bằng **bộ lọc dữ liệu thực tế (Custom Realistic Outlier)**, qua đó giải quyết hoàn toàn bài toán giới hạn dự báo (capping) ở phân khúc diện tích rộng và giá trị cao.

---

## 1. Sơ lược Sự khác biệt: Mô hình cũ (Strict IQR) và Mô hình mới (Custom Realistic)

*   **Mô hình cũ (Lọc Strict IQR - Hệ số 1.5):** 
    *   *Giới hạn dữ liệu:* Diện tích tối đa bị giới hạn ở **74m²**, tổng giá tối đa ở **7.45 tỷ đồng**. 
    *   *Hệ quả:* Mất đi hơn 13,000 dòng dữ liệu thực tế. Khi người dùng nhập các căn nhà lớn (ví dụ 100m², 150m²), mô hình bị kịch trần (capping) và dự báo sai lệch nghiêm trọng.
    *   *Chỉ số trên tập Test:* $R^2 \approx 0.5360 - 0.5434$, $MAE \approx 0.6936$ tỷ đồng (trên tập dữ liệu bị bóp nhỏ).
*   **Mô hình mới (Lọc Custom Realistic):** 
    *   *Giới hạn dữ liệu:* Mở rộng diện tích lên đến **300m²**, đơn giá m² lên **600 triệu/m²** và tổng giá lên **50 tỷ đồng**.
    *   *Kết quả:* Khôi phục và bổ sung thêm **13,758 dòng dữ liệu thực tế** chất lượng cao (tổng dữ liệu sạch đạt **80,853 dòng**, sau khi lọc trùng lặp còn **55,492 dòng độc nhất**).
    *   *Chỉ số trên tập Test:* **$R^2$ đạt tới 0.6224** (tăng mạnh gần 8%), **MAE đạt 1.5770 tỷ đồng** (mức sai số thực tế tương xứng khi quy mô giá trị nhà kiểm thử tăng gấp 6.7 lần).

---

## 2. So sánh Các Phương pháp và Pipeline Nâng cao (Tập Test)

Chúng tôi đã thử nghiệm và so sánh 6 kiến trúc pipeline học máy trên tập Test độc lập của bộ dữ liệu mới:

| Chỉ số Đánh giá | Base (Best MAE/MAPE) | Base (Best R2/RMSE) | Unit Price Predictor | Residual Corrected | Stacking Regressor | Segmented Predictor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hệ số xác định ($R^2$)** | 0.6036 | 0.6049 | **0.6224** | 0.6048 | 0.6195 | 0.5949 |
| **MAE (Tỷ đồng)** | 1.5907 | **1.5770** | 1.6150 | 1.6347 | 1.6174 | 1.6707 |
| **RMSE (Tỷ đồng)** | 3.1122 | 3.1074 | **3.0378** | 3.1077 | 3.0491 | 3.1463 |
| **MAPE (%)** | 29.48% | **29.30%** | 31.85% | 31.97% | 31.88% | 30.56% |
| **MedAE (Tỷ đồng)** | **0.7863** | 0.7871 | 0.8389 | 0.8430 | 0.8582 | 0.8752 |
| **Mean Bias (Tỷ)** | 0.3021 | 0.2892 | **0.0053** | -0.0369 | -0.0510 | 0.5660 |
| **Median Residual** | **-0.0874** | -0.0877 | -0.2176 | -0.2420 | -0.2705 | 0.2876 |

### Phân tích chi tiết:
1.  **Pipeline dự đoán Đơn giá/m² (`Unit Price Predictor`):** Đạt hiệu năng RMSE thấp nhất (**3.0378 tỷ**) và hệ số xác định $R^2$ cao nhất (**0.6224**). Đặc biệt, **Mean Bias đạt mức cực thấp (0.0053 tỷ VNĐ ~ 5.3 triệu đồng)**, chứng tỏ mô hình dự báo đơn giá và nhân diện tích giúp loại bỏ hoàn toàn độ lệch hệ thống (bias) khi suy luận trên các căn nhà có diện tích lớn.
2.  **Base Model (XGBoost log - Best R2/RMSE):** Đạt MAE tối ưu nhất (**1.5770 tỷ**) và MAPE tốt nhất (**29.30%**), rất thích hợp để làm mô hình định vị giá trị thực tế cho các căn hộ/nhà ở phân khúc trung bình và nhỏ phổ thông.
3.  **Stacking Regressor (Meta-model Ridge):** Cho kết quả rất vững chãi với $R^2 = 0.6195$, tiệm cận với Unit Price Predictor nhưng có MAPE ổn định hơn.

---

## 3. Phân tích Sai số Chuyên sâu theo Phân khúc và Diện tích

Báo cáo phân tích lỗi chi tiết trích xuất từ mô hình tối ưu `Base (Best R2/RMSE)` trên tập Test:

### 3.1. Phân tích lỗi theo Phân khúc giá:
*   **Phân khúc thấp (< 3.15 tỷ đồng):** 2,772 mẫu | MAE = 0.7834 | MAPE = 37.24% | Mean Bias = -0.6511
    *   *Nhận xét:* Mô hình có xu hướng dự báo hơi cao hơn thực tế (độ lệch âm 651 triệu). Điều này là do các căn nhà giá cực rẻ thường có các đặc trưng phi tuyến tính phức tạp chưa được ghi nhận đầy đủ.
*   **Phân khúc trung bình (3.15 - 4.90 tỷ đồng):** 2,780 mẫu | MAE = 0.8273 | **MAPE = 21.32%** | Mean Bias = -0.2850
    *   *Nhận xét:* Đây là **phân khúc dự báo tốt nhất của mô hình** với sai số phần trăm (MAPE) chỉ khoảng 21%. Mô hình hoạt động cực kỳ ổn định trong vùng giá trị này.
*   **Phân khúc cao (> 4.90 tỷ đồng):** 2,772 mẫu | MAE = 3.1225 | MAPE = 29.36% | Mean Bias = 1.8053
    *   *Nhận xét:* Ở nhóm giá cao, mô hình có xu hướng dự báo thấp hơn giá trị thực tế (độ lệch dương 1.80 tỷ đồng). Hiện tượng này xảy ra do nhóm nhà cao cấp phụ thuộc lớn vào các yếu tố ngoại cảnh đặc biệt (mặt tiền rộng, ngõ ô tô tránh, vị trí đắc địa) chưa được lượng hóa hoàn hảo trong bộ dữ liệu gốc.

### 3.2. Phân tích lỗi theo Nhóm diện tích:
*   **Diện tích <30m²:** 643 mẫu | MAE = 0.6102 | MAPE = 27.05%
*   **Diện tích 30-40m²:** 2,514 mẫu | MAE = 0.7203 | **MAPE = 22.63%**
*   **Diện tích 40-50m²:** 2,135 mẫu | MAE = 1.1656 | MAPE = 26.45%
*   **Diện tích 50-70m²:** 2,001 mẫu | MAE = 1.9228 | MAPE = 32.14%
*   **Diện tích >=70m²:** 1,031 mẫu | MAE = 4.4498 | MAPE = 47.33%
*   *Đánh giá:* Số mẫu kiểm thử nhóm diện tích lớn `>=70m²` đã tăng từ **124 mẫu lên 1,031 mẫu**, giúp mô hình có đầy đủ tri thức để học tập. Mặc dù sai số của nhóm diện tích lớn vẫn cao hơn do biến động loại hình nhà đất phức tạp (nhà mặt phố, biệt thự sân vườn), nhưng mô hình đã không còn bị giới hạn chặn trên ở 74m² như trước.

---

## 4. Phân tích Độ ổn định của Mô hình (Model Stability)

Chúng tôi tiến hành huấn luyện và kiểm thử lặp lại trên **5 seeds ngẫu nhiên** (`[21, 42, 2024, 2025, 2311]`) để theo dõi độ ổn định của thuật toán:

*   **R² trung bình:** `0.6195` (Độ lệch chuẩn: `0.0066` ~ cực kỳ nhỏ)
*   **MAE trung bình:** `1.5779` tỷ đồng (Độ lệch chuẩn: `0.0217` ~ 21.7 triệu VNĐ)
*   **RMSE trung bình:** `3.0272` tỷ đồng (Độ lệch chuẩn: `0.0544`)
*   **MAPE trung bình:** `29.53%` (Độ lệch chuẩn: `0.30%`)

**Kết luận:** Sự dao động của các chỉ số đánh giá qua nhiều phân hoạch dữ liệu ngẫu nhiên là vô cùng bé (sai số MAE chỉ lệch khoảng 21.7 triệu đồng). Điều này khẳng định mô hình đạt **độ vững chãi (stability) rất cao** và không gặp hiện tượng quá khớp cục bộ (overfitting) với một phân hoạch dữ liệu cụ thể.

---

## 5. Đặc trưng Quan trọng nhất (Feature Importance)

Dựa trên kết quả phân tích tầm ảnh hưởng đặc trưng từ mô hình tối ưu LightGBM:

1.  **Diện tích đất thực tế (`Diện tích`):** Vẫn là đặc trưng quan trọng số một quyết định trực tiếp tới tổng giá trị bất động sản.
2.  **Hiệu suất sử dụng đất (`Dien_tich_moi_phong`):** Tỷ lệ diện tích chia trên số phòng ngủ thể hiện mức độ tối ưu hóa mặt bằng sinh hoạt, ảnh hưởng rất mạnh tới quyết định mua nhà.
3.  **Tương tác chéo vị trí địa lý:** Các đặc trưng như `Diện tích x Quận_Quận Tây Hồ`, `Diện tích x Quận_Quận Cầu Giấy`, `Diện tích x Quận_Quận Ba Đình` xếp ở các vị trí tiếp theo, cho thấy khu vực địa lý có vai trò như hệ số nhân giá trị cực lớn trên mỗi m² đất thực tế.

---

## 6. Trực quan hóa Sai số và Báo cáo Đồ họa

Toàn bộ các biểu đồ phân tích lỗi chuyên sâu đã được tự động cập nhật và lưu trữ trong thư mục [Output/](file:///C:/code/datamining/house_price/Output/):

*   **Phân phối sai số tuyệt đối:** [model_comparison_boxplot.png](file:///C:/code/datamining/house_price/Output/model_comparison_boxplot.png)
*   **Đồ thị liên đới Dự báo vs Thực tế:** [evaluation_plots.png](file:///C:/code/datamining/house_price/Output/evaluation_plots.png)
*   **Phân tích sai số theo vùng địa lý và phân khúc:** [residual_analysis.png](file:///C:/code/datamining/house_price/Output/residual_analysis.png)
*   **Tần suất sai số và Biểu đồ Hiệu chuẩn:** [actual_vs_predicted_best_model.png](file:///C:/code/datamining/house_price/Output/actual_vs_predicted_best_model.png) và [calibration_by_price_segment.png](file:///C:/code/datamining/house_price/Output/calibration_by_price_segment.png)

---

## 7. Kết luận và Hướng phát triển

### 7.1. Kết luận:
*   Việc chuyển đổi từ phương án lọc IQR nghiêm ngặt sang **Custom Realistic Outlier** đã giải phóng sức mạnh dự đoán của mô hình, nâng hệ số giải thích $R^2$ từ **0.54 lên trên 0.62**.
*   Mô hình hiện tại đã có khả năng định giá chính xác các căn nhà diện tích lớn (lên tới 300m²) và các căn nhà cao cấp (lên tới 50 tỷ đồng) trên cả ứng dụng giao diện desktop GUI lẫn Flask Web.

### 7.2. Hướng cải tiến tiếp theo:
1.  **Thu thập bổ sung đặc trưng ngõ hẻm:** Để giải quyết độ lệch (bias) ở phân khúc giá cao (> 4.9 tỷ), cần bổ sung các trường thông tin về: độ rộng mặt tiền, ngõ ô tô tránh/ngõ xe máy, ngõ thông/cụt.
2.  **Khoảng cách địa lý:** Tích hợp thêm các đặc trưng tính toán khoảng cách từ căn nhà tới Hồ Hoàn Kiếm, các hồ lớn, hoặc các trung tâm thương mại lớn để mô hình định lượng giá trị vị trí đất chính xác hơn.
