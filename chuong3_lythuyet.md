# CHƯƠNG 3: CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP LUẬN

Để xây dựng một hệ thống dự báo giá nhà đất có độ chính xác cao và hoạt động ổn định, việc hiểu rõ bản chất toán học và cơ chế hoạt động của các thuật toán học máy là điều tối quan trọng. Chương này trình bày chi tiết cơ sở lý thuyết của bài toán hồi quy trong khai phá dữ liệu, nguyên lý hoạt động của các thuật toán Boosting thế hệ mới, các mô hình tích hợp nâng cao (Ensemble) và phương pháp tối ưu hóa siêu tham số Bayesian bằng Optuna được đề xuất trong đồ án.

---

## 3.1 Khái quát về khai phá dữ liệu và bài toán hồi quy (Regression)

### 3.1.1 Khái phá dữ liệu (Data Mining)
Khai phá dữ liệu là quy trình phát hiện ra các tri thức, các mẫu ẩn giấu, các mối liên hệ phi tuyến tính phức tạp và các quy luật có giá trị từ các tập dữ liệu có quy mô lớn. Quy trình này kết hợp các kỹ thuật của thống kê học, trí tuệ nhân tạo và học máy. Đồ án áp dụng quy trình khai phá dữ liệu khép kín theo mô hình tiêu chuẩn công nghiệp (CRISP-DM), bao gồm các bước: Hiểu dữ liệu, Tiền xử lý, Mô hình hóa, Đánh giá thực nghiệm và Triển khai ứng dụng.

### 3.1.2 Bài toán hồi quy (Regression) trong định giá bất động sản
Trong học máy giám sát (Supervised Learning), bài toán hồi quy hướng tới việc dự báo một biến mục tiêu liên tục $y$ dựa trên một ma trận các biến độc lập đầu vào $X = [x_1, x_2, ..., x_n]$. Đối với bài toán định giá bất động sản tại Hà Nội:
*   Biến mục tiêu liên tục $y$ chính là tổng giá bán của căn nhà tính theo đơn vị tỷ đồng (`Tong_gia_ty`).
*   Các biến độc lập đầu vào $X$ bao gồm các đặc trưng vật lý (Diện tích, số phòng ngủ) và đặc trưng vị trí, pháp lý, loại hình bất động sản.

Mối quan hệ tổng quát giữa biến mục tiêu và các đặc trưng đầu vào có dạng:
$$y = f(X) + \epsilon$$
Trong đó $f(X)$ là hàm số phi tuyến thực tế của thị trường phản ánh sự tương tác đa chiều giữa vị trí địa lý, diện tích và các yếu tố đi kèm; $\epsilon$ là sai số ngẫu nhiên có kỳ vọng bằng 0. Mục tiêu của đồ án là tìm kiếm hàm dự báo $\hat{f}(X)$ sao cho giảm thiểu tối đa các hàm mất mát như sai số tuyệt đối trung bình (MAE) hoặc sai số bình phương trung bình (MSE).

---

## 3.2 Các thuật toán học máy nâng cao (Boosting Regressors)

Mô hình cây quyết định (Decision Tree) đơn lẻ dễ bị hiện tượng quá khớp (overfitting) và có phương sai cao. Để giải quyết vấn đề này, các thuật toán Boosting hoạt động theo nguyên lý huấn luyện tuần tự các cây quyết định yếu (weak learners). Mỗi cây quyết định mới được xây dựng sẽ tập trung học cách sửa sai cho phần dư (residuals) hoặc đạo hàm của hàm mất mát từ các cây quyết định trước đó.

> [!NOTE]
> **Liên hệ Mã nguồn:** Trong hệ thống phát triển, việc import, cấu hình và khởi tạo các mô hình cơ sở này được lập trình tập trung trong tệp module [tuning.py](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/src/tuning.py) và chương trình thực thi chính [train_model.py](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/train_model.py).

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 3.1]**
> *   *Tên hình:* Hình 3.1: Đoạn mã nguồn cấu hình các tham số mặc định của 4 mô hình cơ sở trong train_model.py.
> *   *Mô tả:* Ảnh chụp màn hình đoạn code khai báo `base_models` trong tệp `train_model.py` (từ dòng 94 đến dòng 108).

### 3.2.1 LightGBM (Light Gradient Boosting Machine)
LightGBM là một thuật toán Gradient Boosting mã nguồn mở được phát triển bởi Microsoft. Hai cải tiến cốt lõi của LightGBM là:
*   **GOSS (Gradient-based One-Side Sampling - Chọn mẫu một phía dựa trên gradient):** Thay vì sử dụng toàn bộ các mẫu dữ liệu để tính toán độ giảm entropy khi chia nhánh cây, GOSS giữ lại tất cả các mẫu có gradient lớn (chứa nhiều thông tin lỗi cần học) và lấy mẫu ngẫu nhiên một tỷ lệ nhỏ các mẫu có gradient nhỏ.
*   **EFB (Exclusive Feature Bundling - Liên kết các đặc trưng loại trừ lẫn nhau):** Dữ liệu dạng bảng sau khi mã hóa one-hot thường rất thưa. EFB gộp các đặc trưng thưa ít khi đồng thời khác không vào một đặc trưng duy nhất, làm giảm số lượng thuộc tính đầu vào của cây.

### 3.2.2 XGBoost (Extreme Gradient Boosting)
XGBoost là thuật toán Boosting kinh điển của Chen & Guestrin (2016), tối ưu hóa mạnh mẽ về mặt toán học:
*   **Hàm mục tiêu chuẩn hóa (Regularized Objective):** Hàm mục tiêu ở lượt huấn luyện thứ $t$ có thêm thành phần chính quy hóa (L1/L2) để kiểm soát độ phức tạp của cây quyết định:
$$\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\left(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\right) + \Omega(f_t)$$
Trong đó $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda\sum_{j=1}^{T} w_j^2$ (với $T$ là số lá của cây và $w$ là trọng số các lá).
*   **Tối ưu hóa bằng khai triển Taylor bậc 2:** XGBoost sử dụng xấp xỉ Taylor bậc hai cho hàm mất mát, giúp thuật toán hội tụ nhanh hơn và tìm kiếm trọng số lá cây chính xác hơn thông qua đạo hàm bậc một ($g_i$) và bậc hai ($h_i$).

### 3.2.3 CatBoost (Categorical Boosting)
CatBoost được phát triển bởi Yandex (2018), được thiết kế chuyên biệt để xử lý dữ liệu dạng bảng chứa nhiều biến phân loại chữ:
*   **Ordered Boosting:** Tránh hiện tượng rò rỉ mục tiêu (target leakage) và làm lệch ước lượng phần dư bằng cách áp dụng một cơ chế huấn luyện trên các hoán vị ngẫu nhiên của tập dữ liệu.
*   **Symmetric Trees (Cây đối xứng):** Sử dụng cấu trúc cây quyết định đối xứng (oblivious trees), trong đó mọi nút ở cùng một độ sâu đều sử dụng chung một điều kiện chia nhánh, giúp tăng tốc độ suy luận lên nhiều lần.

### 3.2.4 HistGradientBoosting (Histogram-based Gradient Boosting)
Đây là phiên bản Gradient Boosting tích hợp sẵn trong thư viện scikit-learn:
*   **Binning dữ liệu liên tục:** Chuyển đổi các đặc trưng số liên tục thành các thùng nguyên rời rạc (256 bins) trước khi huấn luyện. Việc quét qua 256 thùng này thay vì sắp xếp lại toàn bộ giá trị số thực giúp giảm độ phức tạp tính toán từ $O(n \log n)$ xuống $O(n)$.

---

## 3.3 Các phương pháp kết hợp mô hình Ensemble

Kỹ thuật Ensemble kết hợp dự đoán của nhiều thuật toán học máy độc lập để tạo ra một mô hình tổng hợp có hiệu năng vượt trội.

> [!NOTE]
> **Liên hệ Mã nguồn:** Toàn bộ logic huấn luyện, kiểm định chéo và cấu trúc lưu trữ của 6 Pipeline hồi quy tích hợp được lập trình chi tiết trong module [model_pipelines.py](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/src/model_pipelines.py) (Hàm `train_all_pipelines`).

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 3.2]**
> *   *Tên hình:* Hình 3.2: Đoạn mã lập trình thuật toán gộp kết quả Stacking Regressor tầng 2 bằng Ridge Regression trong model_pipelines.py.
> *   *Mô tả:* Ảnh chụp màn hình đoạn code huấn luyện Stacking Regressor trong tệp `src/model_pipelines.py` (từ dòng 327 đến dòng 366).

### 3.3.1 Stacking Regressor (Hồi quy đa tầng)
*   **Tầng 1 (Base Models):** Huấn luyện các thuật toán Boosting độc lập (LightGBM, XGBoost, CatBoost) và áp dụng cơ chế K-Fold để lấy dự đoán ngoại tập (OOF).
*   **Tầng 2 (Meta-Model):** Ridge Regression nhận đầu vào là các dự đoán OOF từ Tầng 1 và học cách gán trọng số tối ưu cho từng mô hình cơ sở để đưa ra dự báo tổng hợp cuối cùng.

```mermaid
graph TD
    X[Dữ liệu Đầu vào X] --> M1[LightGBM]
    X --> M2[XGBoost]
    X --> M3[CatBoost]
    M1 -->|Dự đoán OOF| Meta[Ridge Meta-Regressor]
    M2 -->|Dự đoán OOF| Meta
    M3 -->|Dự đoán OOF| Meta
    Meta --> Y[Kết quả Dự báo Tổng hợp]
```

### 3.3.2 Residual Correction Pipeline (Hiệu chỉnh sai số phần dư)
Đây là cấu trúc sửa sai đa cấp:
1.  **Huấn luyện Mô hình chính ($M_{base}$):** Dự báo sơ bộ giá trị $\hat{y}_{base}$.
2.  **Tính toán phần dư:** Đo lường sai số thực tế: $e = y - \hat{y}_{base}$.
3.  **Huấn luyện Mô hình phụ sửa sai ($M_{error}$):** Sử dụng Ridge Regression dự báo phần sai số $e$ dựa trên các đặc trưng đầu vào kết hợp với giá trị dự báo $\hat{y}_{base}$ đã được chia nhóm.
4.  **Dự báo cuối cùng:** $\hat{y}_{final} = \hat{y}_{base} + \hat{e}$.

### 3.3.3 Segmented Predictor Pipeline (Hồi quy phân khúc)
1.  **Xác định phân khúc:** Sử dụng mô hình cơ sở chạy trên tập Validation để xác định các giá trị phân vị ($P_{33}$ và $P_{66}$), chia thị trường thành 3 nhóm giá: Thấp, Trung bình, Cao.
2.  **Huấn luyện chuyên biệt:** Chia tập huấn luyện Train thành 3 tập con tương ứng với 3 phân khúc giá dự đoán và huấn luyện 3 mô hình Boosting con chuyên biệt.
3.  **Suy luận:** Mô hình cơ sở dự đoán sơ bộ để chọn mô hình con phù hợp, sau đó mô hình con đó sẽ đưa ra mức giá cuối cùng.

### 3.3.4 Unit Price Predictor Pipeline (Dự báo Đơn giá)
1.  Tính biến mục tiêu đơn giá đất: $y_{unit} = \frac{Tong\_gia\_ty}{Dien\_tich}$ (Tỷ đồng/$m^2$).
2.  Áp dụng log-transform: $z = \log(y_{unit} + 1)$ và huấn luyện mô hình để dự báo giá trị $z$.
3.  Khi suy luận: Mô hình dự báo ra $\hat{z}$, thực hiện nghịch đảo log và nhân ngược với diện tích thực tế:
$$\hat{y}_{final} = \exp(\hat{z}) \times Dien\_tich$$
Phương pháp này giúp mô hình tự động mở rộng mức giá một cách tuyến tính theo diện tích đối với các căn nhà có diện tích cực lớn.

---

## 3.4 Phương pháp tối ưu hóa siêu tham số bằng Optuna

Hiệu năng của các mô hình Boosting phụ thuộc rất lớn vào việc thiết lập các siêu tham số như tốc độ học, độ sâu của cây, tỷ lệ lấy mẫu dòng/cột.

> [!NOTE]
> **Liên hệ Mã nguồn:** Hàm mục tiêu (objective) và không gian siêu tham số tìm kiếm được định nghĩa chi tiết trong module [tuning.py](file:///c:/2001230490_LeDucLuong/HK%20VI/KhaiPhaDuLieu/DatasetHaNoi/src/tuning.py).

> [!NOTE]
> **[YÊU CẦU CHÈN HÌNH 3.3]**
> *   *Tên hình:* Hình 3.3: Hàm mục tiêu định nghĩa không gian siêu tham số của XGBoost và LightGBM trong tuning.py.
> *   *Mô tả:* Ảnh chụp màn hình mã nguồn định nghĩa hàm `objective_lgb` hoặc `objective_xgb` trong tệp `src/tuning.py` để minh họa không gian tìm kiếm siêu tham số bằng Bayesian.

### 3.4.1 Thuật toán Bayesian Optimization qua TPE (Tree-structured Parzen Estimator)
Optuna áp dụng thuật toán TPE để phân chia các thử nghiệm trước đó thành hai nhóm: nhóm tốt và nhóm kém. Sau đó, nó sử dụng ước lượng mật độ hạt nhân Parzen để đề xuất bộ tham số tiếp theo nằm trong khu vực có xác suất sinh ra kết quả tốt cao nhất, giúp tìm thấy cấu hình tối ưu chỉ sau 30-50 lượt thử nghiệm.

### 3.4.2 Cơ chế cắt tỉa thử nghiệm sớm (Pruning)
Optuna tích hợp cơ chế giám sát tiến độ huấn luyện qua từng vòng. Nếu một thử nghiệm cụ thể có xu hướng cho sai số MAE tệ hơn nhiều so với giá trị trung vị của các thử nghiệm trước đó tại cùng vòng chạy, Optuna sẽ chủ động dừng (prune) thử nghiệm đó ngay lập tức để giải phóng tài nguyên CPU/GPU.
