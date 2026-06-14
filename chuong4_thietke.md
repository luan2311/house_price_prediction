# CHƯƠNG 4: THIẾT KẾ HỆ THỐNG VÀ KIẾN TRÚC ĐỀ XUẤT

Chương này mô tả chi tiết giải pháp thiết kế kiến trúc hệ thống dự báo giá nhà Hà Nội. Để giải quyết triệt để các thách thức thực tế của dữ liệu bất động sản, hệ thống được thiết kế theo một mô hình đường ống (pipeline) khép kín, tích hợp quy trình chống rò rỉ dữ liệu (anti-data-leakage) nghiêm ngặt, hệ thống đặc trưng tương tác hành chính nâng cao (Advanced Feature Engineering) và 6 kiến trúc hồi quy tích hợp đề xuất.

---

## 4.1 Kiến trúc tổng thể của hệ thống

Hệ thống dự báo giá nhà Hà Nội được thiết kế theo kiến trúc đường ống dữ liệu (Data Pipeline) tuyến tính và khép kín nhằm đảm bảo tính nhất quán từ khâu thu nạp dữ liệu thô cho đến khi mô hình hóa và triển khai sản phẩm. Sơ đồ kiến trúc tổng thể của hệ thống bao gồm các khối chức năng chính sau:

1.  **Khối Thu thập và Tiền xử lý dữ liệu thô:** Tiếp nhận bộ dữ liệu, thực hiện kiểm tra và loại bỏ các bản ghi trùng lặp thông tin nhằm đảm bảo tính khách quan và duy nhất của các mẫu thực nghiệm.
2.  **Khối Sinh đặc trưng nâng cao (Feature Engineering):** Tính toán và sinh ra các đặc trưng phi tuyến tính, các nhóm rời rạc diện tích/phòng ngủ và đặc biệt là hệ ma trận đặc trưng tương tác chéo hành chính.
3.  **Khối Phân tách dữ liệu và Chống rò rỉ (Anti-leakage):** Thực hiện phân chia dữ liệu thành 3 tập huấn luyện (Train), kiểm định (Validation) và đánh giá (Test) độc lập. Thiết lập cấu trúc scale dữ liệu thông qua pipeline chuẩn của `scikit-learn`.
4.  **Khối Tối ưu hóa siêu tham số (Optuna Tuning):** Thiết lập các phiên thử nghiệm tự động dựa trên thuật toán Bayesian để tìm kiếm bộ tham số tốt nhất cho các thuật toán Boosting cơ sở.
5.  **Khối Huấn luyện Pipeline nâng cao:** Triển khai huấn luyện song song và độc lập 6 kiến trúc hồi quy (bao gồm các mô hình kết hợp Stacking, Segmented, Residual Correction).
6.  **Khối Đánh giá và Đóng gói:** Đo lường hiệu năng của các Pipeline trên tập Test set bằng bộ chỉ số hồi quy mở rộng, phân tích độ ổn định qua các seeds. Đóng gói mô hình tối ưu ra file `best_model.pkl`.
7.  **Khối Triển khai ứng dụng (Predictor Demo):** Cung cấp giao diện dòng lệnh (CLI) và giao diện đồ họa (GUI Tkinter) tương tác trực quan cho phép người dùng nhập nhanh các thông số nhà đất và trả về giá dự báo thực tế tức thời.

> [!NOTE]
> **Liên hệ Mã nguồn:** Quy trình vận hành luồng dữ liệu tổng thể này được lập trình tuần tự trong tệp chương trình chính [train_model.py](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/train_model.py).

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 4.1]**
> *   *Tên hình:* Hình 4.1: Sơ đồ kiến trúc tổng thể hệ thống dự báo giá nhà Hà Nội.
> *   *Mô tả:* Sơ đồ khối thể hiện luồng đi của dữ liệu từ file dữ liệu thô ban đầu, qua các bước xử lý, phân chia, scale dữ liệu, huấn luyện, đánh giá cho tới khi đóng gói mô hình và xuất ra giao diện người dùng.
> *   *Prompt tiếng Anh gợi ý để AI (như DALL-E, Midjourney) tự động vẽ:* 
>     `"A professional system architecture diagram showing a machine learning pipeline workflow, clean modern minimalist style, tech blue and cream color scheme, white background. Flowchart boxes: 1. Raw Data Ingestion (VN_housing_dataset.csv) -> 2. Data Cleaning & Preprocessing (Google Colab) -> 3. Advanced Feature Engineering (continuous ratios, binning, interaction terms) -> 4. Strict Train/Val/Test Split (75%/10%/15%) -> 5. ColumnTransformer scaling (StandardScaler on Train only) -> 6. Optuna Hyperparameter Tuning (Bayesian TPE) -> 7. Model Training (XGBoost, LightGBM, CatBoost) -> 8. Model Evaluation & Packaging (best_model.pkl) -> 9. CLI & Tkinter GUI Predictor Demo. Connected by neat directed arrows, clear English labeling, diagram, vector graphic, high resolution."`

---

## 4.2 Tiền xử lý dữ liệu và chiến lược chống rò rỉ dữ liệu (Anti-data-leakage)

Trong các bài toán hồi quy sử dụng học máy, **rò rỉ dữ liệu (data leakage)** là nguyên nhân hàng đầu khiến mô hình đạt điểm số rất cao trong quá trình huấn luyện nhưng bị giảm sút nghiêm trọng khi gặp dữ liệu thực tế ngoài đời. Đồ án thiết kế quy trình chống rò rỉ dữ liệu cực kỳ nghiêm ngặt thông qua hai chiến lược:

### 4.2.1 Phân tách dữ liệu Train / Validation / Test độc lập trước khi xử lý
Dữ liệu sau khi làm sạch trùng lặp được phân tách theo tỷ lệ **75% Train / 10% Validation / 15% Test** bằng thư viện `scikit-learn` thông qua hai bước phân tách:
*   **Bước 1:** Chia dữ liệu thành tập Huấn luyện+Kiểm định ($X_{train\_val}$, $y_{train\_val}$ chiếm 85%) và tập Đánh giá độc lập ($X_{test}$, $y_{test}$ chiếm 15%).
*   **Bước 2:** Chia tiếp tập $X_{train\_val}$ thành tập Huấn luyện ($X_{train}$, $y_{train}$ chiếm 75% tổng dữ liệu ban đầu) và tập Kiểm định ($X_{val}$, $y_{val}$ chiếm 10% tổng dữ liệu ban đầu).

Tập Train dùng để huấn luyện mô hình cơ sở; tập Val dùng để kiểm soát lỗi trong quá trình tối ưu hóa siêu tham số (Optuna) và định giá chia phân khúc; tập Test hoàn toàn tách biệt, chỉ được sử dụng ở bước cuối cùng để đo lường hiệu năng thực tế của mô hình.

### 4.2.2 Quy trình tiền xử lý số liệu qua ColumnTransformer
Để ngăn ngừa rò rỉ dữ liệu từ tập Validation và Test sang tập Train qua bước chuẩn hóa thang đo (Feature Scaling), đồ án xây dựng đối tượng `ColumnTransformer` như sau:
```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), NUM_COLS)
    ],
    remainder='passthrough'
)
```
Ở đây, chỉ có các cột số liên tục (`NUM_COLS` gồm Diện tích và Số phòng ngủ) được đưa vào bộ chuẩn hóa `StandardScaler` để đưa về dạng trung bình bằng 0 và độ lệch chuẩn bằng 1. Các biến phân loại đã được mã hóa one-hot (như `Quận_*`, `Loại hình nhà ở_*`, `Giấy tờ pháp lý_*`) được giữ nguyên giá trị 0/1 bằng tham số `passthrough`. 

Hàm `.fit()` của `preprocessor` chỉ được gọi duy nhất trên tập Train để tính toán trung bình và phương sai của tập Train. Sau đó, tập Val và tập Test được chuẩn hóa bằng hàm `.transform()` sử dụng chính các thông số đã tính từ tập Train đó. Điều này đảm bảo mô hình không biết trước bất kỳ thông tin phân phối nào từ tập dữ liệu kiểm thử.

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 4.4]**
> *   *Tên hình:* Hình 4.4: Đoạn mã phân tách dữ liệu và khởi tạo bộ tiền xử lý ColumnTransformer trong train_model.py.
> *   *Mô tả:* Ảnh chụp màn hình đoạn code chia tập dữ liệu train_test_split và cấu hình StandardScaler trong tệp `train_model.py` (từ dòng 71 đến dòng 89).

---

## 4.3 Quy trình trích chọn đặc trưng nâng cao (Advanced Feature Engineering)

Tính năng Feature Engineering quyết định phần lớn sự vượt trội về độ chính xác của đồ án. Hàm `perform_advanced_feature_engineering` trong module `feature_engineering.py` thực hiện sinh ra 4 nhóm đặc trưng mới:

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 4.2]**
> *   *Tên hình:* Hình 4.2: Sơ đồ quy trình trích chọn đặc trưng (Feature Engineering) nâng cao.
> *   *Mô tả:* Sơ đồ thể hiện từ các biến gốc (Diện tích, Phòng ngủ, Quận, Loại hình, Pháp lý) sinh ra các biến tỷ lệ, biến phi tuyến, biến rời rạc hóa và ma trận đặc trưng tương tác hành chính.
> *   *Prompt tiếng Anh gợi ý để AI (như DALL-E, Midjourney) tự động vẽ:*
>     `"A neat flowchart diagram visualizing feature engineering process in machine learning, vector graphics style, blue and grey accents, white background. Inputs on the left: '5 Raw Features (Area, Bedrooms, District, Property Type, Legal Status)'. Arrows point to middle processing blocks: '1. Continuous Ratios (Area per Bedroom)', '2. Non-linear transforms (log, sqrt of Area)', '3. Discretization/Binning (Area groups, Bed groups)', '4. Administrative Interaction Terms (Area x District, Type x District, Legal x District)'. Outputs on the right: 'Expanded Feature Matrix (High-dimensional)'. Clear text labels, clean typography, professional diagrams."`

### 4.3.1 Mã nguồn trích chọn đặc trưng chính
Dưới đây là một phần đoạn mã lập trình hàm sinh đặc trưng được triển khai trong module [feature_engineering.py](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/src/feature_engineering.py):
```python
def perform_advanced_feature_engineering(data):
    df_feat = data.copy()
    
    # 1. Dien_tich_moi_phong
    df_feat['Dien_tich_moi_phong'] = df_feat['Diện tích'] / df_feat['Số phòng ngủ'].clip(lower=1)
    
    # 2. log_dien_tich & sqrt_dien_tich
    df_feat['log_dien_tich'] = np.log1p(df_feat['Diện tích'])
    df_feat['sqrt_dien_tich'] = np.sqrt(df_feat['Diện tích'])
    
    # 3. Nhóm diện tích nâng cao
    df_feat['Nhóm diện tích_<30'] = (df_feat['Diện tích'] < 30).astype(int)
    # ... code binning diện tích và phòng ngủ ...
```

### 4.3.2 Ý nghĩa các nhóm đặc trưng
*   **Đặc trưng tỷ lệ liên tục (`Dien_tich_moi_phong`):** Được tính bằng tỷ lệ giữa diện tích đất chia cho số phòng ngủ. Đặc trưng này phản ánh không gian sinh hoạt trung bình trên mỗi phòng ngủ của căn nhà.
*   **Biến đổi phi tuyến đặc trưng liên tục (`log_dien_tich` & `sqrt_dien_tich`):** Áp dụng phép toán $\log(Diện\_tích)$ và căn bậc hai nhằm nén khoảng biến thiên diện tích cực lớn của biệt thự/nhà mặt phố, giúp các mô hình cây phân nhánh dễ dàng và chuẩn xác hơn.
*   **Rời rạc hóa đặc trưng số (Binning Features):** Tạo ra các biến nhị phân đại diện cho các phân khúc diện tích phổ biến ($<30m^2$, $30-40m^2$, $40-50m^2$, $50-70m^2$, và $>70m^2$) và số phòng ngủ phổ biến (1, 2, 3, và từ 4 phòng ngủ trở lên).
*   **Thiết lập ma trận biến tương tác chéo (Interaction Terms):** Để giúp các mô hình học máy nắm bắt trực tiếp quy luật phân vùng địa lý đô thị, đồ án sinh ra các biến tương tác chéo giữa:
    *   *Diện tích $\times$ Quận/Huyện*: Hệ số đóng góp diện tích thay đổi theo địa lý.
    *   *Loại hình nhà ở $\times$ Quận/Huyện*: Sự chênh lệch giá trị của các phân khúc nhà riêng hay căn hộ chung cư theo từng vùng địa lý.
    *   *Giấy tờ pháp lý $\times$ Quận/Huyện*: Mức độ ảnh hưởng của sổ đỏ/sổ hồng tới giá nhà ở từng khu vực.

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 4.5]**
> *   *Tên hình:* Hình 4.5: Đoạn mã sinh các biến tương tác chéo hành chính trong feature_engineering.py.
> *   *Mô tả:* Ảnh chụp màn hình đoạn code vòng lặp nhân chéo các thuộc tính One-hot với Diện tích và Loại hình trong tệp `src/feature_engineering.py` (từ dòng 30 đến dòng 53).

---

## 4.4 Thiết kế chi tiết 6 cấu trúc Pipeline hồi quy đề xuất

Để tìm ra mô hình dự báo tối ưu nhất, đồ án xây dựng và thực nghiệm đồng thời 6 cấu trúc Pipeline hồi quy nâng cao trong module [model_pipelines.py](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/src/model_pipelines.py):

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 4.3]**
> *   *Tên hình:* Hình 4.3: Sơ đồ kiến trúc Stacking Regressor đa tầng và Segmented Regressor phân khúc giá.
> *   *Mô tả:* Sơ đồ minh họa kiến trúc 2 tầng của Stacking và luồng chia nhánh dữ liệu của Segmented Regressor.
> *   *Prompt tiếng Anh gợi ý để AI (như DALL-E, Midjourney) tự động vẽ:*
>     `"A technical schematic diagram illustrating two machine learning ensemble architectures: Stacking and Segmented regression. Part 1: Stacking Regressor: Base Models (LightGBM, XGBoost, CatBoost) output predictions into a Ridge Meta-Model to produce final output. Part 2: Segmented Regressor: Initial baseline prediction groups samples into 3 price segments (Low, Medium, High), routing to 3 specialized boosting sub-models. Modern clean vector icon style, blue and orange color accents, clean fonts, white background."`

### 4.4.1 Pipeline 1: Base Pipeline (Tối ưu MAE)
Sử dụng thuật toán học máy đơn lẻ tốt nhất (có điểm MAE thấp nhất trên tập Validation sau khi tối ưu tham số bằng Optuna). Mô hình được huấn luyện trên Target đã qua phép biến đổi logarit $z = \log(y + 1)$ để giảm thiểu tác động của các căn nhà giá trị ngoại lai, sau đó lấy hàm ngược $\exp(z) - 1$ để đưa ra dự báo giá cuối cùng.

### 4.4.2 Pipeline 2: Base Pipeline (Tối ưu R2)
Huấn luyện thuật toán đơn lẻ tốt nhất dựa trên tiêu chí tối đa hóa hệ số xác định $R^2$ (đại diện cho khả năng giải thích phương sai của dữ liệu). Mô hình này tập trung giảm thiểu sai số bình phương trung bình (MSE), tức là phạt nặng các lỗi dự đoán lớn.

### 4.4.3 Pipeline 3: Unit Price Predictor Pipeline (Dự báo Đơn giá)
Thay vì dự báo tổng giá bán trực tiếp, Pipeline này tiếp cận bài toán từ góc độ định giá của các chuyên gia bất động sản:
1.  Tính biến mục tiêu mới: $y_{unit} = \frac{Tong\_gia\_ty}{Diện\_tích}$ (tỷ đồng/$m^2$).
2.  Áp dụng biến đổi logarit lên đơn giá: $z_{unit} = \log(y_{unit} + 1)$.
3.  Huấn luyện mô hình cơ sở để dự báo $z_{unit}$.
4.  Khi dự báo trên tập mẫu mới: Mô hình dự báo ra $\hat{z}_{unit}$, thực hiện nghịch đảo log để lấy $\hat{y}_{unit}$, sau đó nhân ngược lại với Diện tích thực tế của căn nhà để thu được tổng giá trị dự báo cuối cùng:
$$\hat{y}_{final} = (\exp(\hat{z}_{unit}) - 1) \times Diện\_tích$$

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 4.6]**
> *   *Tên hình:* Hình 4.6: Đoạn mã lập trình Pipeline dự đoán Đơn giá/m² trong model_pipelines.py.
> *   *Mô tả:* Ảnh chụp màn hình đoạn code huấn luyện và quy đổi ngược đơn giá nhân diện tích trong tệp `src/model_pipelines.py` (từ dòng 208 đến dòng 226).

### 4.4.4 Pipeline 4: Residual Corrected Pipeline (Hiệu chỉnh Sai số phần dư)
Pipeline này hoạt động dựa trên nguyên lý sửa sai (error correction) đa cấp:
1.  Sử dụng mô hình chính $M_1$ để đưa ra dự báo sơ bộ $\hat{y}_{base}$ trên tập dữ liệu.
2.  Tính toán sai số phần dư thực tế trên tập huấn luyện: $e = y - \hat{y}_{base}$.
3.  Thực hiện phân nhóm (binning) giá trị dự đoán $\hat{y}_{base}$ thành đặc trưng mới `pred_base_binned`.
4.  Huấn luyện một mô hình phụ chuyên biệt $M_2$ (sử dụng thuật toán Ridge Regression) để dự báo giá trị sai số $e$ dựa trên toàn bộ các đặc trưng ban đầu kết hợp với biến $\hat{y}_{base}$ và `pred_base_binned`.
5.  Kết quả dự báo cuối cùng là tổng dự báo của mô hình chính và mô hình sửa sai:
$$\hat{y}_{final} = \hat{y}_{base} + \hat{e}$$

### 4.4.5 Pipeline 5: Segmented Predictor Pipeline (Mô hình Phân khúc)
Thị trường nhà đất Hà Nội được chia tách thành các phân khúc giá rất rõ rệt: nhà bình dân (dưới 3 tỷ), nhà trung cấp (3 - 5 tỷ) và biệt thự/nhà mặt phố cao cấp (trên 5 tỷ). Pipeline phân khúc được thiết kế như sau:
1.  Chạy mô hình cơ sở để dự báo giá sơ bộ trên tập Validation.
2.  Tính toán các giá trị phân vị $P_{33}$ (ký hiệu là $Thấp$) và $P_{66}$ (ký hiệu là $Trung$) của giá trị dự báo sơ bộ trên tập Validation để phân tách dữ liệu thành 3 phân khúc (Thấp, Trung bình, Cao).
3.  Chia tập dữ liệu huấn luyện Train thành 3 tập con dựa trên phân khúc giá trị dự báo tương ứng.
4.  Huấn luyện 3 mô hình Boosting độc lập và chuyên biệt cho từng tập dữ liệu phân khúc tương ứng.
5.  Khi dự báo: mô hình cơ sở dự báo sơ bộ để xác định mẫu dữ liệu thuộc phân khúc nào, sau đó chuyển mẫu đó tới mô hình chuyên biệt của phân khúc đó để lấy kết quả cuối cùng.

### 4.4.6 Pipeline 6: Stacking Regressor Pipeline (Hồi quy đa tầng Stacking)
Stacking là phương pháp Ensemble nâng cao sử dụng mô hình học máy đa tầng để kết hợp sức mạnh của nhiều thuật toán cơ sở:
*   **Tầng 1 (Base Models):** Huấn luyện đồng thời 3 thuật toán Boosting mạnh nhất là LightGBM, XGBoost, CatBoost trên tập dữ liệu huấn luyện. Mỗi mô hình đưa ra một kết quả dự báo độc lập cho từng mẫu dữ liệu.
*   **Tầng 2 (Meta-Model):** Sử dụng thuật toán hồi quy Ridge làm Meta-Model. Đầu vào của Meta-Model là ma trận chứa các kết quả dự đoán của các mô hình ở Tầng 1. Meta-Model học cách gán trọng số tối ưu cho từng mô hình cơ sở để đưa ra dự báo tổng hợp cuối cùng nhằm triệt tiêu sai lệch chéo giữa các thuật toán.
