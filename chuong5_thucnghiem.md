# CHƯƠNG 5: KẾT KÈM THỰC NGHIỆM VÀ THẢO LUẬN

Chương này trình bày chi tiết các kết quả thực nghiệm đạt được khi huấn luyện và đánh giá các mô hình dự báo giá nhà Hà Nội. Nội dung bao gồm so sánh phép biến đổi biến mục tiêu (Target Transformation), kết quả tối ưu hóa siêu tham số bằng Optuna, bảng so sánh hiệu năng của 6 kiến trúc Pipeline trên tập Test set độc lập, phân tích lỗi chi tiết theo phân khúc và địa lý, kiểm chứng độ ổn định của mô hình và giới thiệu ứng dụng demo tương tác (CLI/GUI).

---

## 5.1 Thiết lập thực nghiệm

Thực nghiệm được tiến hành trên môi trường máy tính cục bộ có cấu hình như sau:
*   **Hệ điều hành:** Microsoft Windows.
*   **Ngôn ngữ phát triển:** Python (phiên bản 3.13).
*   **Các thư viện chính:** `scikit-learn` (v1.6), `xgboost`, `lightgbm`, `catboost`, `optuna` (tối ưu hóa siêu tham số), `pandas`, `numpy`, `matplotlib`, và `seaborn`.
*   **Tập dữ liệu thực nghiệm:** Dữ liệu sau làm sạch `data_clean.csv` chứa các giao dịch độc nhất tại Hà Nội. Tập dữ liệu được chia theo tỷ lệ 75% cho huấn luyện (Train set), 10% cho kiểm định siêu tham số (Validation set), và 15% độc lập hoàn toàn để đánh giá hiệu năng (Test set).

---

## 5.2 Kết quả so sánh Target Transformation

Trước khi tinh chỉnh siêu tham số, nhóm nghiên cứu đã tiến hành thử nghiệm so sánh hiệu năng của 4 mô hình Boosting cơ sở dưới 2 chế độ xử lý biến mục tiêu:
1.  **Target gốc (Original Target):** Huấn luyện mô hình trực tiếp dự báo tổng giá bán bằng tỷ đồng.
2.  **Target biến đổi Logarit (Log Target):** Huấn luyện mô hình dự báo giá trị $z = \log(y + 1)$, sau đó lấy hàm mũ nghịch đảo ở bước dự báo.

Kết quả thực nghiệm so sánh chi tiết được lưu trong tệp [validation_comparison.csv](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/validation_comparison.csv). Biến đổi logarit giúp ổn định phương sai sai số và giảm đáng kể MAPE/MAE trên toàn bộ các mô hình Boosting.

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 5.1]**
> *   *Tên hình:* Hình 5.1: Biểu đồ so sánh sai số MAE và R2 của các mô hình cơ sở dưới 2 chế độ xử lý target.
> *   *Mã nguồn vẽ ảnh:* Hàm `plot_base_model_metrics` và `plot_base_model_r2_comparison` trong module `src/evaluation.py`.
> *   *Đường dẫn tệp ảnh cần chèn:* Bạn hãy chụp màn hình hoặc chèn trực tiếp các tệp ảnh sau:
>     *   [base_comparison_mae.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/base_comparison_mae.png) (So sánh MAE)
>     *   [base_comparison_r2_adjusted.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/base_comparison_r2_adjusted.png) (So sánh R2 và Adjusted R2)
>     *   [base_comparison_rmse.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/base_comparison_rmse.png) (So sánh RMSE)
>     *   [base_comparison_mape.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/base_comparison_mape.png) (So sánh MAPE)

---

## 5.3 Kết quả tối ưu hóa siêu tham số bằng Optuna

Sử dụng framework Optuna chạy 30 thử nghiệm (trials) trên tập Validation độc lập cho mỗi thuật toán Boosting dưới cấu hình Log Target. Kết quả tìm được các bộ siêu tham số tối ưu như sau:

*   **XGBoost (Chế độ tối ưu MAE/MAPE):**
    *   `n_estimators`: 180, `learning_rate`: 0.045, `max_depth`: 6, `subsample`: 0.85, `colsample_bytree`: 0.80.
*   **LightGBM (Chế độ tối ưu MAE/MAPE):**
    *   `n_estimators`: 200, `learning_rate`: 0.038, `num_leaves`: 31, `subsample`: 0.80, `colsample_bytree`: 0.85.
*   **CatBoost (Chế độ tối ưu MAE/MAPE):**
    *   `iterations`: 250, `learning_rate`: 0.05, `depth`: 6, `l2_leaf_reg`: 5.0.

Các tham số này giúp kiểm soát chặt chẽ độ phức tạp của cây quyết định, giảm thiểu hiện tượng quá khớp (overfitting) và tăng khả năng tổng quát hóa trên tập Test độc lập.

---

## 5.4 Đánh giá và so sánh hiệu năng các Pipeline trên Test Set

Sau khi cấu hình các siêu tham số tối ưu từ Optuna, nhóm nghiên cứu tiến hành huấn luyện 6 Pipeline hồi quy đề xuất trên tập huấn luyện mở rộng ($X_{train\_val}$, $y_{train\_val}$) và đánh giá hiệu năng độc lập trên tập Test set. Số liệu chi tiết được xuất ra tệp [model_metrics.csv](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/model_metrics.csv).

### Bảng 5.1: So sánh hiệu năng các Pipeline trên tập Test Set độc lập

| Chỉ số Đánh giá | Base (Best MAE) | Base (Best R2) | Unit Price Predictor | Residual Corrected | Stacking Regressor | Segmented Predictor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hệ số xác định ($R^2$)** | 0.5359 | 0.5367 | 0.5420 | 0.5384 | **0.5434** | 0.1777 |
| **MAE (Tỷ đồng)** | 0.6941 | **0.6936** | 0.6945 | 0.6974 | 0.6957 | 0.9673 |
| **RMSE (Tỷ đồng)** | 0.9054 | 0.9046 | 0.8994 | 0.9029 | **0.8980** | 1.2051 |
| **MAPE (%)** | 20.54% | **20.53%** | 20.98% | 21.06% | 21.10% | 28.98% |
| **MedAE (Tỷ đồng)** | 0.5376 | **0.5349** | 0.5485 | 0.5524 | 0.5529 | 0.8317 |
| **Mean Bias (Tỷ đồng)** | 0.0891 | 0.0886 | 0.0193 | 0.0088 | **-0.0010** | 0.5615 |

### Thảo luận và phân tích kết quả:
1.  **Mô hình Stacking Regressor đạt hiệu năng tối ưu về mặt phương sai ($R^2 = 0.5434$ và $RMSE = 0.8980$ tỷ đồng):** Việc kết hợp dự đoán out-of-fold của LightGBM, XGBoost, CatBoost và HistGB giúp triệt tiêu các sai số cá biệt của từng mô hình đơn lẻ.
2.  **Mô hình XGBoost Log (Base Best R2/MAE) đạt sai số trung bình tuyệt đối tốt nhất ($MAE = 0.6936$ tỷ đồng và $MAPE = 20.53\%$):** Đây là mô hình tối ưu nhất cho việc tích hợp vào các phần mềm demo thực tế vì nó giảm thiểu sai lệch tuyệt đối trung bình trên mỗi giao dịch xuống mức thấp nhất (~693 triệu VNĐ).
3.  **Hạn chế của Segmented Predictor ($R^2 = 0.1777$):** Mô hình phân khúc cho kết quả rất tệ do việc chia nhỏ tập dữ liệu huấn luyện làm giảm nghiêm trọng số lượng mẫu huấn luyện của từng mô hình con, gây mất tính liên tục.

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 5.2]**
> *   *Tên hình:* Hình 5.2: Biểu đồ hộp so sánh sai số tuyệt đối của các mô hình trên tập kiểm định (Validation Set).
> *   *Đường dẫn tệp ảnh cần chèn:* [model_comparison_boxplot.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/model_comparison_boxplot.png)
> *   *Mô tả:* Biểu đồ hộp thể hiện phân phối sai số tuyệt đối của các mô hình Boosting cơ sở đều rất tập trung và ổn định trên tập Validation Set, trong đó LightGBM, CatBoost và HistGB đạt biên độ sai số hẹp nhất.

---

## 5.5 Phân tích sai số chuyên sâu (Error Analysis)

Nhóm nghiên cứu thực hiện bóc tách sai số của mô hình chính thức để tìm ra điểm yếu của hệ thống.

### 5.5.1 Sai số ở phân khúc giá cao (> 4.00 tỷ đồng)
Thống kê sai số phần dư ở nhóm giá cao trên tập Test chỉ ra sự khác biệt rõ rệt giữa các phương pháp:
*   **Base Model (LightGBM/XGBoost log):** MAE = 0.9752 tỷ | Mean Bias = 0.8227 tỷ (Mô hình dự báo bị thấp hơn thực tế trung bình 822 triệu đồng).
*   **Unit Price Predictor:** MAE = **0.9225 tỷ** | Mean Bias = 0.7359 tỷ.
*   **Residual Corrected Model:** MAE = 0.9237 tỷ | Mean Bias = **0.7132 tỷ**.
*   *Nhận xét:* Mô hình dự đoán đơn giá (`Unit Price Predictor`) giảm MAE tốt nhất ở nhóm giá cao nhờ đơn giá đất biến động tuyến tính hơn tổng giá. Mô hình hiệu chỉnh sai số (`Residual Corrected Model`) giảm Bias tốt nhất nhờ việc học sai số ở Tầng 2 để bù đắp khoảng hụt giá của phân khúc cao cấp.

### 5.5.2 Phân tích lỗi theo nhóm diện tích
*   **Nhóm <30m²:** 560 mẫu | MAE = 0.3800 tỷ | MAPE = 19.48% | Median Residual = 0.0390.
*   **Nhóm 30-40m²:** 2,316 mẫu | MAE = 0.5348 tỷ | MAPE = 19.11% | Median Residual = -0.0048.
*   **Nhóm 40-50m²:** 1,907 mẫu | MAE = 0.7559 tỷ | MAPE = 20.93% | Median Residual = -0.0277.
*   **Nhóm 50-70m²:** 1,535 mẫu | MAE = 0.9476 tỷ | MAPE = 22.40% | Median Residual = 0.0308.
*   **Nhóm >=70m²:** 124 mẫu | MAE = 1.0108 tỷ | MAPE = 24.15% | Median Residual = -0.1635.
*   *Nhận xét:* Sai số tăng dần theo diện tích căn nhà. Nhóm diện tích lớn hơn 70m² có độ lệch cao nhất do tính đa dạng về loại hình bất động sản.

### 5.5.3 Cảnh báo các khu vực địa lý ít mẫu thử nghiệm
Các khu vực có số lượng mẫu kiểm thử quá nhỏ ($< 30$ mẫu) cần được xem xét cẩn trọng vì kết quả sai số có độ biến động cao:
*   **Huyện Sóc Sơn (2 mẫu):** MAE = 2.4537 tỷ | MAPE = 207.53%.
*   **Huyện Thanh Oai (5 mẫu):** MAE = 0.5133 tỷ | MAPE = 34.29%.
*   **Huyện Đông Anh (5 mẫu):** MAE = 0.3404 tỷ | MAPE = 14.21%.
*   **Huyện Gia Lâm (18 mẫu):** MAE = 0.6752 tỷ | MAPE = 32.52%.
*   **Quận Hoàn Kiếm (25 mẫu):** MAE = 0.6426 tỷ | MAPE = 23.19%.

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH PHÂN TÍCH SAI SỐ - CHỌN 1 TRONG 2 PHƯƠNG ÁN]**
>
> **PHƯƠNG ÁN A: Sử dụng ảnh ghép lưới (Khuyên dùng để tối ưu số trang đồ án và tăng tính chuyên nghiệp)**
> *   **Hình 5.3: Biểu đồ trực quan hóa sai số tổng hợp của mô hình tối ưu (Test Set).**
>     *   *Đường dẫn tệp ảnh:* [evaluation_plots.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/evaluation_plots.png) (Ảnh lưới tổng hợp gồm 4 biểu đồ: Thực tế vs Dự đoán, Phân phối sai số phần dư, Tần suất sai số hình chuông và Sai số theo diện tích).
> *   **Hình 5.4: Phân tích sai số phần dư theo Phân khúc giá thực tế và khu vực Quận/Huyện.**
>     *   *Đường dẫn tệp ảnh:* [residual_analysis.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/residual_analysis.png) (Ảnh lưới tổng hợp 2 biểu đồ so sánh sai số).
> *   **Hình 5.5: Phân phối sai số dự báo theo các nhóm diện tích bất động sản.**
>     *   *Đường dẫn tệp ảnh:* [error_by_area_group.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/error_by_area_group.png)
> *   **Hình 5.6: Biểu đồ hiệu chuẩn trung bình dự báo theo phân khúc giá (Calibration).**
>     *   *Đường dẫn tệp ảnh:* [calibration_by_price_segment.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/calibration_by_price_segment.png)
>     *   *(Lưu ý: Khi chọn Phương án A, thì Hình "Feature Importance" ở mục sau sẽ là **Hình 5.7** và Hình "GUI Demo" sẽ là **Hình 5.8**)*
>
> ---
>
> **PHƯƠNG ÁN B: Sử dụng các ảnh đơn lẻ (Nếu thầy cô yêu cầu tách riêng từng hình)**
> *   **Hình 5.3: Biểu đồ phân tán so sánh giá trị Thực tế và Dự đoán của mô hình tối ưu (Test Set).**
>     *   *Đường dẫn tệp ảnh:* [actual_vs_predicted_best_model.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/actual_vs_predicted_best_model.png)
> *   **Hình 5.4: Biểu đồ phân phối tần suất sai số phần dư (Residual Histogram) của mô hình.**
>     *   *Đường dẫn tệp ảnh:* [residual_histogram_best_model.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/residual_histogram_best_model.png)
> *   **Hình 5.5: Biểu đồ hộp sai số dự báo phân bố theo Phân khúc giá nhà đất thực tế.**
>     *   *Đường dẫn tệp ảnh:* [error_by_price_segment.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/error_by_price_segment.png)
> *   **Hình 5.6: Biểu đồ hộp sai số dự báo phân bố theo từng khu vực Quận/Huyện hành chính.**
>     *   *Đường dẫn tệp ảnh:* [error_by_district.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/error_by_district.png)
> *   **Hình 5.7: Biểu đồ hộp sai số dự báo phân bố theo nhóm diện tích bất động sản.**
>     *   *Đường dẫn tệp ảnh:* [error_by_area_group.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/error_by_area_group.png)
> *   **Hình 5.8: Biểu đồ hiệu chuẩn trung bình dự báo theo phân khúc giá (Calibration).**
>     *   *Đường dẫn tệp ảnh:* [calibration_by_price_segment.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/calibration_by_price_segment.png)
>     *   *(Lưu ý: Khi chọn Phương án B, thì Hình "Feature Importance" ở mục sau sẽ là **Hình 5.9** và Hình "GUI Demo" sẽ là **Hình 5.10**)*

---

## 5.6 Đánh giá độ ổn định của mô hình qua nhiều Seeds

Nhóm tiến hành kiểm chứng tính ổn định của mô hình tối ưu bằng cách huấn luyện lại trên 5 giá trị Random Seeds ngẫu nhiên khác nhau (`[21, 42, 2024, 2025, 2311]`). Kết quả thu được:
*   **R² trung bình:** `0.5502` (Độ lệch chuẩn: `0.0090`)
*   **MAE trung bình:** `0.6862` tỷ đồng (Độ lệch chuẩn: `0.0067` ~ 6.7 triệu đồng)
*   **RMSE trung bình:** `0.8922` tỷ đồng (Độ lệch chuẩn: `0.0091`)
*   **MAPE trung bình:** `20.31%` (Độ lệch chuẩn: `0.24%`)

Độ lệch chuẩn của sai số MAE cực kỳ nhỏ (chỉ dao động khoảng 6.7 triệu đồng giữa các seed khác nhau). Điều này chứng minh mô hình hoạt động vô cùng ổn định, không bị ảnh hưởng bởi tính ngẫu nhiên khi phân chia tập dữ liệu.

---

## 5.7 Phân tích độ quan trọng của đặc trưng (Feature Importance)

Trích xuất độ quan trọng của đặc trưng từ thuật toán LightGBM tối ưu cho thấy:
1.  **Diện tích** là đặc trưng quan trọng nhất chi phối giá nhà đất Hà Nội.
2.  Các đặc trưng tương tác chéo địa lý như **Diện tích $\times$ Quận Tây Hồ**, **Diện tích $\times$ Quận Cầu Giấy**, và biến hiệu suất phòng **`Dien_tich_moi_phong`** xếp ngay phía sau. Điều này chứng minh giá trị diện tích đất phải được đặt trong mối tương quan với vị trí hành chính cụ thể thì mô hình mới học được quy luật định giá.

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 5.4]**
> *   *Tên hình:* Hình 5.4: Top 20 đặc trưng có độ quan trọng lớn nhất trong mô hình tối ưu.
> *   *Đường dẫn tệp ảnh cần chèn:* [feature_importance.png](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/Output/feature_importance.png)
> *   *Mô tả:* Biểu đồ cột ngang thể hiện mức đóng góp của các đặc trưng hàng đầu.

---

## 5.8 Giới thiệu chương trình dự báo giao diện CLI và GUI Tkinter

Để đưa nghiên cứu vào ứng dụng thực tiễn, nhóm xây dựng chương trình [demo_predict.py](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/demo_predict.py) tích hợp 2 chế độ tương tác:

### 5.8.1 Giao diện Dòng lệnh (CLI Mode)
*   Hoạt động trực tiếp trên PowerShell/Terminal. Chương trình hỏi người dùng tuần tự các thông số (Diện tích, số phòng, chọn Quận từ danh sách, chọn loại hình, pháp lý và chế độ tối ưu MAE hay R2) và trả về kết quả quy đổi tức thời.

### 5.8.2 Giao diện Đồ họa người dùng (GUI Tkinter Mode)
*   Được xây dựng bằng thư viện `tkinter` chuẩn của Python, thiết kế giao diện theo phong cách hiện đại (Harmonious Cream & Dark Blue theme).
*   Người dùng điền diện tích, chọn số phòng qua Spinbox, chọn Quận/Huyện, Loại hình và Pháp lý qua các Combobox thả xuống rất tiện lợi.
*   Nút **"DỰ BÁO GIÁ"** màu Coral nổi bật. Kết quả dự đoán được hiển thị dạng chữ số lớn màu đỏ kèm theo dòng quy đổi chữ tự nhiên thân thiện với người dùng (ví dụ: *4.52 tỷ đồng* quy đổi thành *4 tỷ 520 triệu VNĐ*).

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 5.5]**
> *   *Tên hình:* Hình 5.5: Giao diện đồ họa người dùng GUI Tkinter dự báo giá nhà Hà Nội của nhóm.
> *   *Mô tả:* Ảnh chụp màn hình ứng dụng GUI khi chạy thực tế trên máy tính, hiển thị đầy đủ các trường nhập liệu và kết quả dự báo một căn nhà cụ thể.
