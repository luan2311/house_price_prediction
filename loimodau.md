# LỜI MỞ ĐẦU

Trong kỷ nguyên số hóa hiện nay, sự phát triển vượt bậc của công nghệ thông tin và đặc biệt là trí tuệ nhân tạo (AI) đã mang lại những biến đổi sâu sắc trong mọi lĩnh vực của đời sống kinh tế - xã hội. Trong đó, khoa học dữ liệu (Data Science) và khai phá dữ liệu (Data Mining) nổi lên như những công cụ cốt lõi, giúp chuyển hóa các nguồn dữ liệu khổng lồ, hỗn tạp thành những tri thức có giá trị cao, hỗ trợ đắc lực cho quy trình ra quyết định của con người. 

Thị trường bất động sản là một trong những cột trụ kinh tế quan trọng của quốc gia, nhưng tại Việt Nam nói chung và Thành phố Hà Nội nói riêng, thị trường này vẫn đối mặt với thách thức lớn về tính minh bạch thông tin. Việc định giá bất động sản truyền thống hiện nay chủ yếu phụ thuộc vào kinh nghiệm chủ quan của các môi giới hoặc quy trình thẩm định thủ công tốn kém nhiều thời gian, nhân lực và dễ dẫn đến sai lệch do bất đối xứng thông tin. Xuất phát từ thực tiễn cấp thiết đó, nhóm nghiên cứu đã lựa chọn và thực hiện đề tài đồ án học phần: **"Ứng dụng Học máy Nâng cao và Các Phương pháp Ensemble Dự báo Giá nhà tại Hà Nội"**.

Đồ án này hướng tới việc xây dựng một hệ thống khai phá dữ liệu khép kín và tự động hóa cao, ứng dụng các thuật toán học máy Boosting thế hệ mới (LightGBM, XGBoost, CatBoost, HistGradientBoosting) kết hợp với các kỹ thuật tích hợp mô hình Ensemble nâng cao (Stacking, Hiệu chỉnh sai số phần dư, Hồi quy đơn giá và Hồi quy phân khúc) cùng giải pháp tối ưu hóa siêu tham số Bayesian qua Optuna để dự báo giá nhà đất một cách khách quan, chính xác và có độ ổn định cao.

Nội dung báo cáo đồ án được cấu trúc thành 6 chương chính như sau:
*   **Chương 1: Tổng quan đồ án** – Giới thiệu về đặt vấn đề, mục tiêu, tính mới, đối tượng và phạm vi nghiên cứu của đề tài.
*   **Chương 2: Quy trình tiền xử lý dữ liệu trên Google Colab** – Mô tả chi tiết 14 bước xử lý làm sạch dữ liệu thô, loại bỏ outliers, xử lý dữ liệu khuyết thiếu và chuẩn hóa cấu trúc bảng trên môi trường đám mây Google Colab.
*   **Chương 3: Cơ sở lý thuyết và phương pháp luận** – Trình bày nền tảng toán học của các thuật toán Boosting và các mô hình tích hợp Ensemble được đề xuất.
*   **Chương 4: Thiết kế hệ thống và kiến trúc đề xuất** – Mô tả chi tiết sơ đồ kiến trúc hệ thống, quy trình chống rò rỉ dữ liệu (Anti-leakage) và kỹ thuật sinh đặc trưng tương tác hành chính nâng cao.
*   **Chương 5: Kết quả thực nghiệm và thảo luận** – Trình bày các bảng số liệu so sánh hiệu năng các pipeline trên Test set, phân tích lỗi chuyên sâu, độ ổn định qua seeds, phân tích feature tầm quan trọng và giới thiệu ứng dụng demo CLI/GUI.
*   **Chương 6: Kết luận và hướng phát triển** – Tổng kết các kết quả đạt được, chỉ ra các hạn chế và đề xuất các hướng đi nâng cấp mô hình tiếp theo.

Nhóm nghiên cứu xin bày tỏ lòng biết ơn sâu sắc đến Ban Giám hiệu Trường Đại học Công thương Thành phố Hồ Chí Minh và quý Thầy Cô khoa Công nghệ Thông tin đã tạo điều kiện học tập tốt nhất cho nhóm. Đặc biệt, nhóm xin gửi lời cảm ơn chân thành và sâu sắc nhất tới **ThS. Nguyễn Thị Thùy Trang**, người cô đã tận tình định hướng, chỉ bảo và cung cấp những tài liệu, ý kiến đóng góp quý báu trong suốt quá trình nhóm triển khai đề tài này.

Mặc dù đã có nhiều cố gắng đầu tư nghiên cứu và hoàn thiện, đồ án chắc chắn khó tránh khỏi những thiếu sót ngoài ý muốn do giới hạn về mặt thời gian và kinh nghiệm thực tế. Nhóm nghiên cứu rất mong nhận được những ý kiến đóng góp, nhận xét và phê bình quý báu của quý Thầy Cô hội đồng để đồ án tiếp tục được phát triển và ứng dụng thực tiễn tốt hơn.

**Nhóm thực hiện: Nhóm 5**
