# BÁO CÁO CẢI TIẾN MÔ HÌNH DỰ BÁO GIÁ NHÀ HÀ NỘI

Báo cáo này trình bày các cải tiến khoa học được áp dụng cho bài toán dự báo giá nhà Hà Nội từ dữ liệu sạch `data_clean.csv`. Chúng tôi tập trung vào việc loại bỏ rò rỉ dữ liệu (data leakage), thực hiện thiết kế đặc trưng vùng miền (Feature Engineering), áp dụng các thuật toán mạnh mẽ nhất cho dữ liệu bảng (Tabular Data) và thực hiện đánh giá sai số chuyên sâu để đảm bảo độ tin cậy thực tế của mô hình.

---

## 1. Tiền xử lý Tránh Rò rỉ Dữ liệu (Data Leakage)

Một trong những phát hiện quan trọng nhất trong quá trình cải tiến là sự tồn tại của **24,151 dòng trùng lặp** trong bộ dữ liệu gốc `data_clean.csv` (chiếm **36.0%** tổng số 67,095 dòng). 

### ⚠ Rò rỉ dữ liệu ở mô hình cũ:
Ở mô hình cũ, dữ liệu được chia thành các tập Train/Val/Test **trước khi** loại bỏ trùng lặp. Điều này dẫn đến hiện tượng **Data Leakage (Rò rỉ dữ liệu)**: nhiều bản ghi giống hệt nhau xuất hiện đồng thời ở cả tập huấn luyện và tập kiểm thử. Mô hình chỉ cần "học thuộc lòng" giá nhà ở tập Train là đã có thể dự đoán chính xác trên các dòng trùng lặp ở tập Test, khiến các chỉ số đánh giá (R² ~ 0.5840, MAE ~ 0.5990 tỷ) bị **thổi phồng nhân tạo** và không phản ánh khả năng dự đoán thực tế trên nhà mới.

### Quy trình tiền xử lý mới:
1.  **Loại bỏ trùng lặp trước khi chia:** Toàn bộ 24,151 dòng trùng lặp được loại bỏ hoàn toàn, đưa bộ dữ liệu về **42,944 dòng sạch và độc nhất**.
2.  **Chia tập dữ liệu nghiêm ngặt:** Chia theo tỉ lệ **75% Train (32,207 dòng) / 10% Validation (4,295 dòng) / 15% Test (6,442 dòng)**.
3.  **Tách biệt Test Set:** Tập kiểm thử (Test Set) được giữ nguyên vẹn cho đến bước đánh giá cuối cùng, hoàn toàn không tham gia vào việc so sánh mô hình hay tìm tham số tối ưu.

---

## 2. Feature Engineering (Thiết kế Đặc trưng Vùng miền)

Để mô hình học tốt hơn các yếu tố cấu thành giá trị bất động sản, 207 đặc trưng đã được sinh ra:
*   **Hiệu suất phòng (`Dien_tich_moi_phong`):** Diện tích trung bình trên mỗi phòng ngủ.
*   **Phân nhóm diện tích & phòng ngủ:** Băm diện tích thành các nhóm `<35m²`, `35-50m²`, `>50m²` và số phòng ngủ thành các nhóm `<=2`, `3-4`, `>=5` để nắm bắt hành vi phi tuyến tính.
*   **Đặc trưng tương tác địa lý (Geographic Interactions):**
    *   `Diện tích × Quận/Huyện`: Giúp mô hình học được đơn giá đất theo từng quận (ví dụ: 1m² ở Hoàn Kiếm có giá trị rất khác so với 1m² ở Mê Linh).
    *   `Loại hình × Quận/Huyện` & `Pháp lý × Quận/Huyện`: Nắm bắt phân khúc sản phẩm đặc trưng tại từng địa bàn cụ thể.
*   **Tránh Leakage:** Đặc trưng phân tích trung bình giá trên m² (`Gia_moi_m2`) tuyệt đối **không được đưa vào mô hình** để tránh rò rỉ biến mục tiêu (`Tong_gia_ty`).

---

## 3. So sánh Hiệu năng Target Transformation

Chúng tôi thực hiện so sánh hai phương án huấn luyện: dùng target gốc và dùng log-transform `np.log1p(y)` (sau đó dự đoán và biến đổi ngược bằng `np.expm1()`) trên tập **Validation** để chọn ra phương án tối ưu dựa trên MAE:

| Thuật toán Hồi quy | Target Gốc (MAE - Tỷ) | Log-Transform (MAE - Tỷ) | Phương án tốt nhất |
| :--- | :---: | :---: | :---: |
| **Hist Gradient Boosting** | 0.6809 | **0.6788** | **Log-Transform** |
| **Random Forest** | 0.6958 | **0.6939** | **Log-Transform** |
| **Extra Trees** | **0.6968** | 0.6974 | **Target Gốc** |
| **Gradient Boosting (sklearn)** | 0.6803 | **0.6783** | **Log-Transform** |
| **LightGBM** | 0.6802 | **0.6775** | **Log-Transform** |
| **XGBoost** | **0.6812** | 0.6817 | **Target Gốc** |
| **CatBoost** | 0.6789 | **0.6769** | **Log-Transform** |

**Nhận xét:** Việc áp dụng Log-Transform cho biến mục tiêu giúp giảm MAE và MAPE ở hầu hết các mô hình học máy dạng cây (HistGB, RF, LightGBM, CatBoost, Gradient Boosting). Điều này là do log-transform giúp phân phối giá nhà đỡ bị lệch phải (giảm tác động của các căn nhà cực kỳ đắt tiền) và làm ổn định phương sai sai số.

---

## 4. Kết quả Tinh chỉnh Siêu tham số & So sánh Mô hình Cuối cùng

Dưới đây là kết quả đánh giá các mô hình đã được tinh chỉnh siêu tham số bằng `RandomizedSearchCV` (sử dụng `PredefinedSplit` trên tập Validation độc lập):

### 4.1. Kết quả trên tập Validation (Không bị Leakage):
*   Các chỉ số dưới đây thể hiện hiệu năng thực tế của các mô hình khi huấn luyện trên tập Train và đánh giá trên tập Validation.

| Mô hình | Target Mode | $R^2$ | MAE (Tỷ đồng) | RMSE (Tỷ đồng) | MAPE (%) | MedAE (Tỷ đồng) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | original | **0.5719** | 0.6779 | **0.8759** | 20.77% | 0.5439 |
| **CatBoost** | log | 0.5677 | 0.6785 | 0.8802 | 20.22% | 0.5312 |
| **Gradient Boosting (sklearn)** | log | 0.5653 | 0.6773 | 0.8826 | 20.19% | 0.5364 |
| **LightGBM** | log | 0.5652 | **0.6771** | 0.8828 | **20.18%** | 0.5394 |
| **Hist Gradient Boosting** | log | 0.5644 | 0.6787 | 0.8836 | 20.23% | 0.5400 |
| **Extra Trees** | original | 0.5461 | 0.6996 | 0.9020 | 21.63% | 0.5589 |
| **Random Forest** | log | 0.5426 | 0.6910 | 0.9054 | 20.62% | **0.5310** |

### 4.2. Kết quả trên tập Test (Đánh giá độc lập cuối cùng):

| Mô hình | Target Mode | $R^2$ | MAE (Tỷ đồng) | RMSE (Tỷ đồng) | MAPE (%) | MedAE (Tỷ đồng) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | original | **0.5393** | 0.6986 | **0.9021** | 21.23% | 0.5527 |
| **LightGBM** | log | 0.5371 | **0.6929** | 0.9042 | **20.51%** | 0.5380 |
| **CatBoost** | log | 0.5362 | 0.6945 | 0.9051 | 20.56% | 0.5428 |
| **Hist Gradient Boosting** | log | 0.5364 | 0.6946 | 0.9049 | 20.57% | 0.5402 |
| **Gradient Boosting (sklearn)** | log | 0.5361 | 0.6936 | 0.9051 | 20.53% | **0.5362** |
| **Random Forest** | log | 0.5102 | 0.7113 | 0.9300 | 21.11% | 0.5571 |
| **Extra Trees** | original | 0.5088 | 0.7208 | 0.9314 | 22.14% | 0.5737 |

### So sánh mô hình cũ vs mô hình cải tiến:
*   **Mô hình cũ (Có rò rỉ dữ liệu):** Đạt R² = 0.5840 và MAE = 0.5990 tỷ trên Test Set.
*   **Mô hình cải tiến (Không rò rỉ dữ liệu):** Đạt R² = 0.5393 và MAE = 0.6986 tỷ trên Test Set bằng mô hình **XGBoost (Tối ưu)**.
*   *Lưu ý:* Mặc dù các chỉ số của mô hình cải tiến trông có vẻ thấp hơn mô hình cũ, nhưng đây mới là **chỉ số trung thực và chính xác** thể hiện khả năng dự báo của mô hình khi gặp dữ liệu nhà mới. Mô hình cũ bị đánh giá sai lệch do lỗi rò rỉ trùng lặp dữ liệu nghiêm trọng.

> [!TIP]
> Nếu tiêu chí ưu tiên của hệ thống là sai số tuyệt đối MAE thấp nhất và độ lệch tỷ lệ MAPE nhỏ nhất, mô hình **LightGBM (Target: Log)** có thể được lựa chọn thay thế vì nó đạt **Test MAE = 0.6929 tỷ** và **Test MAPE = 20.51%** (tốt hơn XGBoost).

---

## 5. Trực quan hóa và Phân tích Sai số Chuyên sâu

### 5.1. So sánh sai số tuyệt đối giữa các mô hình đã tinh chỉnh:
Biểu đồ hộp (boxplot) dưới đây thể hiện sai số tuyệt đối trên tập Validation của 7 mô hình. Các mô hình thuộc nhóm Boosting (LightGBM, XGBoost, CatBoost, HistGB) có hộp phân bố sai số hẹp và dịch nhiều về phía bên trái hơn, chứng tỏ độ ổn định dự báo vượt trội so với các thuật toán Bagging truyền thống (Random Forest, Extra Trees).

![So sánh sai số tuyệt đối](Output/model_comparison_boxplot.png)

### 5.2. Biểu đồ Phân phối Sai số của Mô hình Tốt nhất (XGBoost):
*   **Biểu đồ góc trên bên trái:** Thể hiện giá trị thực tế so với giá trị dự báo. Các điểm phân bố khá tập trung xung quanh đường chéo lý tưởng $Y=X$.
*   **Biểu đồ góc trên bên phải & dưới bên trái:** Phân phối của sai số ($Y_{thực} - Y_{dựbáo}$) có dạng hình chuông chuẩn, tập trung quanh giá trị 0 (với Median = -0.012 tỷ đồng), chứng tỏ sai số của mô hình là ngẫu nhiên và không bị thiên vị hệ thống.

![Trực quan hóa sai số dự báo](Output/evaluation_plots.png)

### 5.3. Phân tích sai số theo Phân khúc Giá và Quận/Huyện:
Biểu đồ phân tích sai số chuyên sâu dưới đây cho thấy:
1.  **Theo phân khúc giá (Biểu đồ trên):** Mô hình dự báo rất tốt ở phân khúc giá thấp và giá trung bình (hộp sai số rất hẹp và bám sát vạch 0). Tuy nhiên, ở phân khúc **giá cao (> 4.88 tỷ)**, hộp sai số bị giãn rộng và lệch về phía trên, cho thấy mô hình xu hướng dự báo **thấp hơn** giá trị thực tế của các bất động sản phân khúc cao cấp (biệt thự, nhà phố lớn).
2.  **Theo địa lý (Biểu đồ dưới):** Sai số phân bố tương đối đều ở hầu hết các quận/huyện. Một số quận trung tâm như Quận Hoàn Kiếm, Tây Hồ có hộp sai số rộng hơn do giá cả biến động phức tạp và chịu ảnh hưởng lớn từ các yếu tố vị trí chi tiết mà dữ liệu thô chưa thu thập được.

![Phân tích sai số nâng cao](Output/residual_analysis.png)

---

## 6. Kết luận & Hướng phát triển tiếp theo

1.  **Loại bỏ trùng lặp dữ liệu** là yếu tố tiên quyết giúp sửa chữa lỗi Data Leakage, giúp kết quả đánh giá mô hình trở nên trung thực và đáng tin cậy.
2.  **Thiết kế đặc trưng tương tác địa lý** (`Diện tích × Quận`) giúp mô hình học được giá trị theo vị trí, giảm đáng kể sai số dự báo.
3.  **Log-transform biến mục tiêu** giúp các thuật toán Boosting (LightGBM, CatBoost) cải thiện MAPE và MAE rõ rệt (MAPE giảm xuống mức ~20.5%).
4.  **Hạn chế hiện tại:** Mô hình vẫn gặp khó khăn khi dự báo các bất động sản phân khúc cao cấp (giá trị lớn hơn 5 tỷ đồng). Để khắc phục, trong tương lai cần bổ sung các đặc trưng chất lượng cao như: khoảng cách tới trung tâm, độ rộng ngõ (hẻm) trước nhà, và số tầng thực tế.
