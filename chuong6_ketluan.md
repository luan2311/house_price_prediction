# CHƯƠNG 6: KẾT LẬN VÀ HƯỚNG PHÁT TRIỂN

Chương này tổng kết lại toàn bộ quá trình nghiên cứu, thiết kế hệ thống và đánh giá mô hình học máy nâng cao dự báo giá nhà Hà Nội. Đồng thời chỉ rõ các kết quả đạt được, những hạn chế còn tồn tại và đề xuất hướng phát triển tiếp theo để nâng cao độ chính xác của mô hình trong tương lai.

---

## 6.1 Những kết quả đạt được

Đồ án **"Ứng dụng Học máy Nâng cao và Các Phương pháp Ensemble Dự báo Giá nhà tại Hà Nội"** đã hoàn thành đầy đủ các mục tiêu đề ra ban đầu cả về mặt lý thuyết lẫn thực tiễn triển khai:

1.  **Làm sạch dữ liệu thô và xây dựng quy chuẩn:** Loại bỏ triệt để các tin đăng trùng lặp, bóc tách chuỗi và quy đổi thành công đơn vị giá trị về đơn vị chuẩn tỷ đồng (`Tong_gia_ty`).
2.  **Khắc phục hoàn toàn lỗi rò rỉ dữ liệu (Anti-data-leakage):** Áp dụng thiết lập chia dữ liệu độc lập trước khi xử lý, sử dụng đối tượng `ColumnTransformer` của scikit-learn để chuẩn hóa thuộc tính chỉ dựa trên thống kê của tập huấn luyện (Train set), loại bỏ các thuộc tính gây rò rỉ mục tiêu như đơn giá/m² đăng tin. Điều này đảm bảo kết quả hiệu năng đánh giá trên tập Test set là thực tế và trung thực.
3.  **Thiết kế hệ thống đặc trưng nâng cao (Advanced Feature Engineering):** Tạo thành công ma trận biến tương tác chéo hành chính phi tuyến tính giữa Diện tích, Loại hình và Pháp lý đối với Quận/Huyện cụ thể, giúp mô hình học được cấu trúc phân bổ giá nhà theo quy hoạch địa lý đô thị Hà Nội.
4.  **Huấn luyện và so sánh các kiến trúc Pipeline đa dạng:** Thực nghiệm thành công 6 Pipeline hồi quy phức tạp. Qua đó chứng minh tính hiệu quả vượt trội của mô hình **Stacking Regressor** (kết hợp LightGBM, XGBoost, CatBoost, HistGB qua Meta-Regressor Ridge) về khả năng giải thích phương sai ($R^2 = 0.5434$), và mô hình **XGBoost Log target** tối ưu về mặt sai số thực tế ($MAE = 0.6936$ tỷ đồng).
5.  **Đóng gói và triển khai ứng dụng tương tác:** Mô hình tối ưu được đóng gói thành file nhị phân `.pkl`, tích hợp thành công vào chương trình dự báo tương tác hỗ trợ cả giao diện dòng lệnh CLI và giao diện đồ họa GUI Tkinter trực quan, thân thiện với người dùng cuối.

---

## 6.2 Các hạn chế còn tồn tại

Mặc dù đạt được những cải tiến vượt bậc so với các mô hình hồi quy cơ sở ban đầu, hệ thống vẫn tồn tại một số điểm hạn chế:

1.  **Sai số còn cao ở phân khúc bất động sản giá trị lớn (> 4 tỷ đồng):** Mặc dù Unit Price Predictor và Residual Correction đã giảm bias đáng kể, sai số tuyệt đối của nhóm nhà đất cao cấp vẫn cao do tính chất độc bản và sự biến động phức tạp của phân khúc này.
2.  **Thiếu hụt các đặc trưng vi mô quan trọng:** Giá trị bất động sản thực tế chịu ảnh hưởng rất mạnh bởi các yếu tố ngõ ngách (độ rộng ngõ trước nhà, ngõ thông hay ngõ cụt), độ rộng mặt tiền, số tầng xây dựng thực tế và hướng nhà. Các thông tin này bị khuyết thiếu rất nặng trong dữ liệu cào trực tuyến (như cột Dài, Rộng, Số tầng phải bỏ đi vì khuyết trên 50%), khiến mô hình thiếu cơ sở để định giá chi tiết.
3.  **Sự mất cân bằng dữ liệu địa lý:** Các khu vực trung tâm và quận mới phát triển có số lượng tin đăng rất dồi dào, giúp mô hình học rất tốt. Ngược lại, các huyện ngoại thành (như Phúc Thọ, Đan Phượng, Sóc Sơn) có quá ít mẫu thực nghiệm, dẫn đến sai số MAPE ở các khu vực này bị thổi phồng và thiếu tính ổn định.

---

## 6.3 Hướng nghiên cứu và phát triển tiếp theo

Từ những kết quả đạt được và các hạn chế nêu trên, nhóm nghiên cứu đề xuất các hướng phát triển tiếp theo cho đề tài:

1.  **Mở rộng và thu thập bổ sung dữ liệu:** Tích hợp các công cụ cào dữ liệu nâng cao để thu thập thêm các trường thông tin về độ rộng ngõ trước nhà, khoảng cách tới mặt phố chính và số tầng thực tế. Đồng thời tập trung cào thêm mẫu giao dịch tại các quận/huyện ngoại thành để cân bằng dữ liệu địa lý.
2.  **Tích hợp tọa độ GPS và khoảng cách địa lý:** Chuyển đổi địa chỉ đăng tin thành tọa độ địa lý chính xác (Kinh độ/Vĩ độ) bằng API Geocoding, tính toán khoảng cách từ căn nhà tới hồ lớn, trung tâm quận, ga tàu điện hoặc các tiện ích công cộng lớn để làm biến đầu vào trực tiếp cho mô hình.
3.  **Thử nghiệm các kiến trúc mạng nơ-ron sâu:** Áp dụng các mô hình học sâu chuyên biệt cho dữ liệu dạng bảng (Tabular Deep Learning) như TabNet hoặc FT-Transformer để so sánh hiệu năng với các thuật toán Boosting dạng cây hiện tại.
4.  **Nâng cấp ứng dụng giao diện:** Phát triển giao diện dự báo từ GUI Tkinter cục bộ lên thành ứng dụng web trực tuyến (Web App sử dụng Streamlit hoặc Next.js) kết hợp bản đồ vệ tinh tương tác để tăng tính tiếp cận cho người dùng phổ thông.
