# Dự án Dự báo Giá nhà Hà Nội (Hanoi House Price Prediction)

Dự án này tập trung vào việc nghiên cứu, phát triển và tối ưu hóa các mô hình học máy hiện đại để dự báo giá nhà tại Hà Nội từ tập dữ liệu sạch `data_clean.csv`. Dự án giải quyết triệt để các bài toán kỹ thuật thực tế như rò rỉ dữ liệu (data leakage), giảm hiện tượng hồi quy về trung bình và sai số ở phân khúc giá trị cao.

---

## Thông số hiện tại

Các thông số dưới đây được cập nhật theo kết quả mới nhất trong `Datasets/` và `Output/`:

| Chỉ số | Giá trị | Nguồn |
| --- | ---: | --- |
| Số mẫu dữ liệu sạch | 55,492 | `Datasets/data_clean.csv` |
| R² tốt nhất | 0.6240 | `Output/model_metrics.csv` |
| Pipeline có R²/RMSE tốt nhất | Unit Price Predictor | `Output/best_model_info.json` |
| MAE tốt nhất | 1.5802 tỷ VNĐ | `Output/model_metrics.csv` |
| Pipeline có MAE/MAPE tốt nhất | Base (Best R2/RMSE) | `Output/best_model_info.json` |
| RMSE tốt nhất | 3.0311 tỷ VNĐ | `Output/model_metrics.csv` |
| MAPE tốt nhất | 29.29% | `Output/model_metrics.csv` |

Trang chủ và trang Analytics của Flask web hiện đọc trực tiếp các file kết quả này, nên sau khi huấn luyện lại mô hình chỉ cần cập nhật thư mục `Output/` và `Datasets/` là số liệu web sẽ tự đổi theo.

---

## 1. Cấu trúc Thư mục và File trong Dự án

Dưới đây là sơ đồ chi tiết các thành phần chính của mã nguồn:

### A. Tệp cấu hình và huấn luyện ở thư mục gốc
*   [train_model.py]: File chính thực hiện toàn bộ luồng huấn luyện mô hình. Bao gồm đọc dữ liệu, lọc bỏ trùng lặp (chống data leakage), chia tập Train/Val/Test, gọi các hàm tối ưu siêu tham số bằng Optuna, huấn luyện 6 pipeline lớn, xuất kết quả đánh giá và lưu trữ mô hình tốt nhất vào `Output/best_model.pkl`.
*   [reprocess_data.py]: Script xử lý lại dữ liệu sạch phục vụ cập nhật tập `Datasets/data_clean.csv` trước khi huấn luyện hoặc đánh giá lại mô hình.
*   [demo_predict.py]: Chương trình dự đoán giao diện người dùng. Có khả năng tự động phát hiện môi trường:
    *   **Tkinter GUI:** Giao diện đồ họa tiện lợi để nhập diện tích, số phòng, chọn quận/huyện, loại nhà, pháp lý và chế độ tối ưu.
    *   **CLI Mode:** Giao diện dòng lệnh dự phòng khi chạy trên môi trường không hỗ trợ đồ họa.
*   [baocao_mohinh_gia_nha.md]: Báo cáo khoa học chi tiết về kết quả thử nghiệm, bảng so sánh hiệu năng các pipeline, phân tích độ ổn định qua nhiều seed và đề xuất định hướng cải tiến.

### B. Thư mục mã nguồn chính [src/]
*   [src/config.py]: Lưu trữ các cấu hình chung (đường dẫn dữ liệu, cột target, danh sách random seeds, các cột đặc trưng số liên tục).
*   [src/feature_engineering.py]: Thực hiện sinh đặc trưng nâng cao (tỷ lệ diện tích/phòng ngủ, log diện tích, phân nhóm và các đặc trưng tương tác chéo địa lý như Diện tích x Quận, Loại hình x Quận,...). Đồng thời định nghĩa hàm tái tạo đặc trưng `reconstruct_features_for_row` phục vụ cho suy luận (inference).
*   [src/model_pipelines.py]: Định nghĩa các cấu trúc pipeline (Base Model, Unit Price Predictor, Residual Corrected Model với Ridge Regression tầng 2, Segmented Predictor và Stacking Regressor).
*   [src/tuning.py]: Triển khai thuật toán tối ưu hóa siêu tham số (Hyperparameter Tuning) tự động bằng thư viện **Optuna** nhằm giảm thiểu sai số MAE hoặc RMSE.
*   [src/evaluation.py]: Tính toán các chỉ số đánh giá sai số mở rộng (R², Adjusted R², MAE, RMSE, MAPE, MedAE, Bias) và xuất bản 9 biểu đồ phân tích lỗi chuyên sâu vào thư mục `Output/`.

### C. Ứng dụng Web Flask [Web_NhaHaNoi/]
*   [Web_NhaHaNoi/app.py]: Server Flask quản lý ứng dụng web. Định nghĩa các API routes:
    *   `/` (Home): Trang giới thiệu đề tài và số liệu tổng quan, tự đọc số mẫu từ `Datasets/data_clean.csv` và chỉ số tốt nhất từ `Output/model_metrics.csv`.
    *   `/predict`: Giao diện nhập thông tin bất động sản và trả về giá dự báo tức thời qua AJAX.
    *   `/analytics`: Hiển thị bảng số liệu so sánh hiệu năng của các pipeline từ `Output/model_metrics.csv` cùng các biểu đồ trực quan hóa sai số từ thư mục `Output/`.
*   **templates/** và **static/**: Chứa mã nguồn HTML/CSS/JS cho giao diện web.

### D. Dữ liệu, mô hình và kết quả [Datasets/] / [Output/]
*   [Datasets/data_clean.csv]: Tập dữ liệu sạch đang được dùng cho huấn luyện, thống kê trang chủ và suy luận.
*   [Output/model_metrics.csv]: Bảng so sánh các pipeline theo R², Adjusted R², MAE, RMSE, MAPE, MedAE và Bias.
*   [Output/best_model_info.json]: Tóm tắt pipeline tốt nhất theo nhóm tiêu chí R²/RMSE và MAE/MAPE.
*   [Output/best_model.pkl]: Gói mô hình tốt nhất được web Flask và chương trình demo nạp để dự đoán.
*   [Output/*.png] và [Output/*.csv]: Các biểu đồ, bảng phân tích lỗi, feature importance và kết quả validation/test.

### E. Thư mục Jupyter Notebook [Colab/]
*   [Colab/TienXuLyDuLieu.ipynb]: Ghi nhận toàn bộ quá trình xử lý dữ liệu thô ban đầu từ file `VN_housing_dataset.csv` để sinh ra file sạch `data_clean.csv`.

---

## 2. Luồng Hoạt động (Workflow) của Dự án

```mermaid
graph TD
    A[Dữ liệu gốc VN_housing_dataset.csv] -->|Tiền xử lý & Loại outlier ở Colab| B(data_clean.csv)
    B -->|Chống rò rỉ dữ liệu bằng train_model.py| C(Loại bỏ hoàn toàn các dòng trùng lặp)
    C -->|Feature Engineering nâng cao| D(Sinh thêm đặc trưng tương tác chéo địa lý & phân nhóm)
    D -->|Chia dữ liệu| E[Train Set / Val Set / Test Set]
    E -->|Optuna Tuning| F[Tìm tham số tối ưu riêng cho MAE và RMSE]
    F -->|Huấn luyện & So sánh| G[6 Kiến trúc Pipeline khác nhau]
    G -->|Đánh giá và Xuất kết quả| H[Vẽ 9 biểu đồ phân tích lỗi & Ghi best_model.pkl]
    H -->|Suy luận thực tế| I{Nạp best_model.pkl}
    I -->|Flask Web Server| J[Web_NhaHaNoi/app.py]
    I -->|Tkinter GUI / CLI| K[demo_predict.py]
```

---

## 3. Hướng dẫn Chạy Dự án

### Bước 1: Cài đặt thư viện cần thiết
Đảm bảo bạn đã cài đặt Python 3.8+ và các thư viện cần thiết. Chạy lệnh sau ở thư mục gốc:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn flask optuna lightgbm xgboost catboost
```
*(Nếu một số thư viện Boosting như lightgbm, xgboost, catboost không cài đặt được, hệ thống sẽ tự động chuyển sang cấu hình HistGradientBoostingRegressor dự phòng).*

### Bước 2: Huấn luyện mô hình
Chạy file [train_model.py] để bắt đầu quá trình trích xuất đặc trưng, tối ưu hóa siêu tham số bằng Optuna và xuất bản mô hình:
```bash
python train_model.py
```
Sau khi chạy xong, mô hình tối ưu cùng các báo cáo, biểu đồ sẽ được lưu tại thư mục `Output/`.

### Bước 3: Sử dụng ứng dụng dự đoán

#### Phương án 1: Sử dụng Desktop GUI / CLI
Chạy file [demo_predict.py] để sử dụng giao diện cửa sổ Tkinter:
```bash
python demo_predict.py
```
*(Nếu môi trường không hỗ trợ giao diện đồ họa, chương trình sẽ tự động chuyển sang chế độ tương tác trên dòng lệnh CLI. Bạn cũng có thể ép chạy CLI bằng lệnh `python demo_predict.py --cli`).*

#### Phương án 2: Sử dụng Giao diện Web Flask
Di chuyển vào thư mục [Web_NhaHaNoi/] và chạy server:
```bash
cd Web_NhaHaNoi
python app.py
```
Sau đó mở trình duyệt web truy cập địa chỉ: `http://127.0.0.1:5000/` để sử dụng.
