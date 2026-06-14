# CHƯƠNG 2: QUY TRÌNH TIỀN XỬ LÝ DỮ LIỆU TRÊN GOOGLE COLAB

Trong các dự án khai phá dữ liệu và học máy, chất lượng dữ liệu đầu vào quyết định phần lớn sự thành bại của mô hình. Dữ liệu bất động sản được thu thập từ các nguồn tin rao bán trực tuyến thường chứa nhiều nhiễu, thông tin không đồng nhất, dữ liệu khuyết thiếu và các giá trị ngoại lai do nhập liệu sai lệch. 

Chương này trình bày chi tiết quy trình tiền xử lý dữ liệu thô từ tệp dữ liệu `VN_housing_dataset.csv` bằng công cụ Google Colab thông qua tệp notebook `TienXuLyDuLieu.ipynb`. Quy trình được thực hiện tuần tự qua **13 cell code lệnh chính** (kết hợp với **1 cell thuyết minh dạng văn bản/markdown**, tạo thành tổng số 14 cell trong tệp notebook) nhằm chuẩn hóa và làm sạch dữ liệu trước khi đưa vào huấn luyện mô hình.

---

## 2.1 Giới thiệu chung về Notebook xử lý dữ liệu và môi trường Google Colab

Để thực hiện tiền xử lý dữ liệu hiệu năng cao và dễ dàng trực quan hóa kết quả trung gian, nhóm nghiên cứu lựa chọn môi trường phát triển **Google Colab** (sử dụng tài nguyên GPU/CPU đám mây miễn phí) kết hợp với các thư viện xử lý số liệu mạnh mẽ của ngôn ngữ Python. Tệp notebook `TienXuLyDuLieu.ipynb` được thiết kế theo dạng đường ống (pipeline) tuần tự, nơi đầu ra của bước trước là đầu vào của bước sau. 

Mục tiêu cốt lõi của quy trình này là làm sạch bộ dữ liệu thô gồm các tin đăng bán nhà tại Hà Nội, loại bỏ các thuộc tính rác, quy chuẩn hóa đơn vị đo lường và định giá, xử lý các ô trống (NaN), loại bỏ nhiễu ngoại lai (Outliers) và mã hóa các biến phân loại thành dạng số nhị phân để mô hình học máy có thể tiếp nhận.

---

## 2.2 Chi tiết các bước xử lý dữ liệu qua từng Cell

Dưới đây là mô tả chi tiết chức năng, mã nguồn chính, phân tích kỹ thuật và chỉ dẫn hình ảnh minh họa cho từng bước trong notebook (gồm 13 cell code chạy lệnh và 1 cell markdown).

### 2.2.1 Cell 1 (Code): Khởi tạo môi trường và Import thư viện phân tích
*   **Mục đích:** Khai báo các thư viện chuẩn của Python để phục vụ cho tính toán ma trận, thao tác bảng dữ liệu và vẽ biểu đồ trực quan.
*   **Mã nguồn thực hiện:**
    ```python
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    ```
*   **Phân tích kỹ thuật:**
    *   `pandas` (được import dưới bí danh `pd`): Thư viện cấu trúc dữ liệu bảng hiệu năng cao, cung cấp đối tượng `DataFrame` giúp xử lý các hàng và cột dễ dàng.
    *   `numpy` (bí danh `np`): Hỗ trợ tính toán số học, thao tác mảng nhiều chiều và xử lý các giá trị khuyết thiếu dạng `np.nan`.
    *   `matplotlib.pyplot` (`plt`) và `seaborn` (`sns`): Bộ đôi thư viện đồ họa mạnh mẽ hỗ trợ vẽ biểu đồ phân phối, boxplot và ma trận tương quan.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.1]**
    > *   *Tên hình:* Hình 2.1: Chạy cell import thư viện trên giao diện Google Colab.
    > *   *Mô tả:* Ảnh chụp màn hình Cell 1 trong Google Colab sau khi chạy thành công (không báo lỗi).

---

### 2.2.2 Cell 2 (Code): Tải và khám phá cấu trúc dữ liệu thô
*   **Mục đích:** Tải tệp dữ liệu gốc lên bộ nhớ tạm thời của Colab, đọc file CSV và kiểm tra cấu trúc sơ bộ (số lượng dòng, cột và kiểu dữ liệu).
*   **Mã nguồn thực hiện:**
    ```python
    df = pd.read_csv('VN_housing_dataset.csv')
    print("Số dòng, số cột:", df.shape)
    print("\n--- 5 dòng đầu ---")
    display(df.head())
    ```
*   **Phân tích kỹ thuật:**
    *   Hàm `pd.read_csv()` tải dữ liệu thô vào bộ nhớ. Kết quả in ra thuộc tính `df.shape` cho biết số lượng mẫu thu thập ban đầu là rất lớn.
    *   Hàm `display(df.head())` xuất ra giao diện trực quan 5 dòng đầu của DataFrame, giúp lập trình viên quan sát trực tiếp định dạng của các trường thông tin. Ta nhận thấy dữ liệu các cột diện tích, mặt tiền bị dính chữ (như "m²", "m"), cột giá không đồng nhất đơn vị (tỷ, triệu), và có sự xuất hiện của cột chỉ số rác `Unnamed: 0`.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.2]**
    > *   *Tên hình:* Hình 2.2: Kích thước và 5 dòng đầu tiên của bộ dữ liệu thô bất động sản.
    > *   *Mô tả:* Ảnh chụp kết quả hiển thị bảng dữ liệu thô sau khi chạy Cell 2 trên Colab, bôi đỏ các cột bị dính chữ và cột rác `Unnamed: 0`.

---

### 2.2.3 Cell 3 (Code): Loại bỏ cột thừa và trích xuất dữ liệu số từ chuỗi văn bản
*   **Mục đích:** Xóa cột chỉ mục tự động của Excel (`Unnamed: 0`) và sử dụng biểu thức chính quy (Regular Expression) để bóc tách phần số từ các chuỗi văn bản ở cột diện tích và các kích thước khác.
*   **Mã nguồn thực hiện:**
    ```python
    import re
    # Cột "Unnamed: 0" chỉ là số thứ tự rác -> bỏ
    df = df.drop(columns=['Unnamed: 0'])
    
    # Hàm lấy con số đầu tiên trong chuỗi: "46 m²" -> 46.0 ; "12.75 m" -> 12.75
    def extract_number(text):
        if pd.isna(text):
            return np.nan
        match = re.search(r'[-+]?\d*\.\d+|\d+', str(text))
        if match:
            return float(match.group())
        return np.nan

    # Áp dụng cho các cột liên tục bị dính chữ
    df['Diện tích'] = df['Diện tích'].apply(extract_number)
    # Thực hiện tương tự với các cột kích thước khác (Dài, Rộng, v.v. nếu có)
    ```
*   **Phân tích kỹ thuật:**
    *   Lệnh `df.drop(columns=[...])` loại bỏ cột rác để tối ưu hóa bộ nhớ.
    *   Biểu thức chính quy `[-+]?\d*\.\d+|\d+` giúp tìm kiếm các số thực (có dấu thập phân) hoặc số nguyên nằm bên trong chuỗi văn bản bất kỳ. Hàm `apply()` duyệt qua từng dòng và ép kiểu số về `float`, chuẩn hóa các cột số liên tục về định dạng toán học chuẩn để mô hình có thể tính toán được.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.3]**
    > *   *Tên hình:* Hình 2.3: Đoạn mã nguồn trích xuất dữ liệu số và kết quả kiểu dữ liệu sau chuyển đổi.
    > *   *Mô tả:* Ảnh chụp mã nguồn Cell 3 và log in ra kiểu dữ liệu của các cột sau khi trích xuất (đã chuyển từ `object` sang `float64`).

---

### 2.2.4 Cell 4 (Code): Quy đổi và đồng nhất đơn vị giá bán bất động sản
*   **Mục đích:** Giải quyết vấn đề nghiêm trọng nhất của cột mục tiêu: Giá bán đăng tin có đơn vị hỗn hợp ("tỷ", "triệu/m²", "triệu"). Cell này quy đổi tất cả các hình thức định giá về một đơn vị thống nhất là **Tỷ đồng Việt Nam** (`Tong_gia_ty`).
*   **Mã nguồn thực hiện:**
    ```python
    def parse_gia_per_m2(x):
        if pd.isna(x):
            return np.nan
        s = str(x).lower().strip()
        # Biện pháp xử lý tách số và quy đổi đơn vị...
        # Nếu đơn vị chứa "triệu/m2" hoặc "tr/m2", nhân với diện tích để ra tổng giá
        # Nếu đơn vị chứa "tỷ", giữ nguyên hoặc chia tỷ lệ tương ứng
        # Kết quả trả về là giá trị quy đổi dạng Tỷ đồng
        ...
    # Tạo biến mục tiêu chuẩn Tong_gia_ty
    df['Tong_gia_ty'] = df['Giá'].apply(parse_gia) # (Hàm logic xử lý chi tiết trong notebook)
    ```
*   **Phân tích kỹ thuật:**
    *   Thuộc tính giá của tin rao thường có 3 dạng chính: giá trọn gói (ví dụ: "3.2 tỷ"), giá trên một mét vuông (ví dụ: "80 triệu/m²"), và giá thuê hoặc giá rẻ (ví dụ: "500 triệu").
    *   Hàm logic trong cell tiến hành lọc chuỗi bằng biểu thức Regex để bóc tách con số giá trị và ký hiệu đơn vị đi kèm. Đối với giá tính theo m², thuật toán sẽ tự động nhân với cột `Diện tích` đã làm sạch ở Cell 3 để sinh ra tổng giá trị căn nhà. Đơn vị đầu ra cuối cùng được ấn định là "Tỷ đồng" để tránh các con số quá lớn gây mất ổn định khi lan truyền ngược trong thuật toán học máy.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.4]**
    > *   *Tên hình:* Hình 2.4: Kết quả cột Tong_gia_ty sau khi quy đổi từ cột Giá thô.
    > *   *Mô tả:* Ảnh chụp bảng dữ liệu hiển thị hai cột song song: cột `Giá` thô (chứa chuỗi văn bản hỗn hợp) và cột `Tong_gia_ty` (chứa số thực chuẩn tỷ đồng) để đối chiếu tính chính xác.

---

### 2.2.5 Cell 5 (Code): Phân tích tỷ lệ khuyết thiếu của dữ liệu (Missing Values)
*   **Mục đích:** Thống kê chi tiết số lượng ô trống và tỷ lệ phần trăm thiếu hụt dữ liệu trên từng trường thông tin để làm căn cứ đưa ra phương án điền khuyết thích hợp.
*   **Mã nguồn thực hiện:**
    ```python
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(1)
    bang_thieu = pd.DataFrame({
        'So_o_thieu': missing,
        'Ti_le_pct': missing_pct
    }).sort_values(by='So_o_thieu', ascending=False)
    print("Thống kê dữ liệu khuyết:")
    display(bang_thieu)
    ```
*   **Phân tích kỹ thuật:**
    *   Lệnh `df.isna().sum()` đếm số lượng giá trị `NaN` trên mỗi cột.
    *   Bảng kết quả được sắp xếp giảm dần. Qua phân tích, nhóm nghiên cứu phát hiện các cột vật lý như `Dài` (chiều sâu nhà), `Rộng` (mặt tiền) và `Số tầng` có tỷ lệ khuyết thiếu cực kỳ lớn (trên 50-70% số lượng mẫu). Điều này là do người đăng tin thường bỏ qua các chi tiết này khi đăng bài. Ngược lại, các thông tin cốt lõi như `Diện tích`, `Quận`, `Giá` có tỷ lệ khuyết rất thấp.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.5]**
    > *   *Tên hình:* Hình 2.5: Bảng thống kê số lượng và tỷ lệ phần trăm ô khuyết thiếu của các thuộc tính.
    > *   *Mô tả:* Ảnh chụp bảng kết quả hiển thị của Cell 5, chỉ rõ các cột bị khuyết nặng trên 50%.

---

### 2.2.6 Cell 6 (Code): Xử lý dữ liệu khuyết thiếu theo nhóm đặc trưng
*   **Mục đích:** Áp dụng các chiến thuật xử lý khuyết thiếu phù hợp với từng thuộc tính để vừa giữ lại tối đa thông tin hữu ích, vừa không làm sai lệch đặc trưng học của mô hình.
*   **Mã nguồn thực hiện:**
    ```python
    # Nhóm 1: Bỏ các cột thiếu quá nhiều (>50%)
    df = df.drop(columns=['Dài', 'Rộng', 'Số tầng'])
    
    # Nhóm 2: Cột phân loại thiếu vừa phải -> điền nhãn riêng "Không rõ"
    df['Giấy tờ pháp lý'] = df['Giấy tờ pháp lý'].fillna('Không rõ')
    
    # Nhóm 3: Cột số liên tục -> điền bằng trung vị (median)
    median_rooms = df['Số phòng ngủ'].median()
    df['Số phòng ngủ'] = df['Số phòng ngủ'].fillna(median_rooms)
    
    # Loại bỏ các hàng bị thiếu cột mục tiêu (nếu có)
    df = df.dropna(subset=['Tong_gia_ty', 'Diện tích'])
    ```
*   **Phân tích kỹ thuật:**
    *   **Bỏ cột:** Do `Dài`, `Rộng`, và `Số tầng` thiếu trên 50%, việc cố gắng điền khuyết (imputation) sẽ tạo ra rất nhiều dữ liệu giả lập mang tính chủ quan, gây nhiễu cực mạnh cho mô hình. Vì vậy giải pháp tối ưu là loại bỏ hoàn toàn các cột này.
    *   **Điền khuyết biến phân loại:** Đối với `Giấy tờ pháp lý`, thay vì điền bằng giá trị xuất hiện nhiều nhất (mode) là "Sổ đỏ/Sổ hồng", nhóm chọn điền giá trị khuyết thành một phân loại mới mang tên `"Không rõ"`. Điều này phản ánh đúng thực tế thị trường: những nhà không ghi rõ pháp lý thường có rủi ro cao hơn và giá trị giao dịch thường thấp hơn.
    *   **Điền khuyết biến số:** Đối với `Số phòng ngủ`, nhóm sử dụng giá trị trung vị (`median`) thay vì trung bình (`mean`) vì số phòng ngủ là biến rời rạc và trung vị giúp tránh tạo ra các số lẻ vô lý (ví dụ: 3.4 phòng ngủ).
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.6]**
    > *   *Tên hình:* Hình 2.6: Cấu trúc bộ dữ liệu sau khi thực hiện loại bỏ cột khuyết và điền khuyết thiếu.
    > *   *Mô tả:* Ảnh chụp thông tin DataFrame (`df.info()`) sau khi chạy Cell 6, chứng minh tất cả các cột được giữ lại đều có số lượng dòng phi khuyết (Non-Null Count) bằng nhau và bằng kích thước bộ dữ liệu.

---

### 2.2.7 Cell 7 (Code): Trực quan hóa giá trị ngoại lai (Outliers)
*   **Mục đích:** Sử dụng các biểu đồ phân phối trực quan để phát hiện các giá trị dị biệt quá lớn của Diện tích và Tổng giá (ví dụ: diện tích hàng ngàn m², hoặc giá bán hàng ngàn tỷ đồng) để đưa ra ngưỡng lọc phù hợp.
*   **Mã nguồn thực hiện:**
    ```python
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    # Boxplot diện tích
    axes[0,0].boxplot(df['Diện tích'], vert=False)
    axes[0,0].set_title('Boxplot Diện tích (m²) - có outlier khổng lồ')
    
    # Histogram diện tích
    axes[0,1].hist(df['Diện tích'], bins=50, color='skyblue')
    axes[0,1].set_title('Phân phối Diện tích (m²)')
    
    # Tương tự vẽ Boxplot và Histogram cho Tổng giá tỷ...
    plt.tight_layout()
    plt.show()
    ```
*   **Phân tích kỹ thuật:**
    *   Biểu đồ **Boxplot (Biểu đồ hộp)** vẽ một chiếc hộp từ phân vị 25% đến 75%, với hai râu đại diện cho khoảng dữ liệu bình thường. Các điểm nằm ngoài khoảng này (các dấu chấm/vạch riêng lẻ) chính là các Outliers toán học.
    *   Biểu đồ **Histogram (Biểu đồ tần suất)** của dữ liệu thô cho thấy sự lệch phải cực kỳ nghiêm trọng (Right-skewed). Hầu hết dữ liệu tập trung ở khoảng diện tích < 100m² và giá < 10 tỷ, nhưng có một vài mẫu kéo dài đến vô tận làm biểu đồ bị nén phẳng ở khoảng giữa. Những điểm ngoại lai này sẽ kéo lệch đường hồi quy của các thuật toán học máy, khiến mô hình dự báo sai lệch lớn ở phân khúc phổ thông.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.7]**
    > *   *Tên hình:* Hình 2.7: Biểu đồ hộp và biểu đồ tần suất trực quan hóa outlier của diện tích và tổng giá.
    > *   *Mô tả:* Ảnh chụp 4 đồ thị đầu ra của Cell 7 trên Colab, chỉ rõ các điểm outlier kéo dài sang bên phải.

---

### 2.2.8 Cell 8 (Code): Loại bỏ Outliers bằng phương pháp IQR (Hệ số 1.5)
*   **Mục đích:** Thực hiện thuật toán lọc bỏ tự động các dòng dữ liệu dị biệt dựa trên khoảng tứ phân vị (IQR) truyền thống sử dụng hệ số tiêu chuẩn 1.5.
*   **Mã nguồn thực hiện:**
    ```python
    # Lọc IQR với hệ số 1.5
    Q1 = df['Diện tích'].quantile(0.25)
    Q3 = df['Diện tích'].quantile(0.75)
    IQR = Q3 - Q1
    # Thực hiện lọc bỏ ngoài biên...
    ```
*   **Phân tích kỹ thuật:**
    *   Công thức IQR truyền thống xác định các điểm nằm ngoài đoạn $[Q1 - 1.5 \times IQR, Q3 + 1.5 \times IQR]$ là outlier và loại bỏ. Khi chạy hệ số nghiêm ngặt 1.5 này, một số lượng lớn các căn biệt thự có diện tích lớn hoặc nhà mặt phố giá cao bị xóa bỏ, làm giảm tính đa dạng phân khúc của dữ liệu.

---

### 2.2.9 Cell 9 (Markdown): Thuyết minh phương án nới lỏng dữ liệu (Quy tắc hệ số 3.0)
*   **Mục đích:** Ghi nhận và thuyết minh về mặt khoa học lý do tại sao nhóm quyết định lựa chọn Phương án 2 (IQR hệ số 3.0) thay vì Phương án 1 (IQR hệ số 1.5) cho bài toán dự báo giá nhà.
*   **Nội dung thuyết minh:** 
    *   Thị trường bất động sản Hà Nội có biên độ giá và diện tích rất rộng. Các sản phẩm như biệt thự đơn lập, nhà mặt phố ở các quận trung tâm thường có diện tích và tổng giá bán vượt xa các căn hộ chung cư thông thường.
    *   Nếu áp dụng hệ số IQR nghiêm ngặt 1.5, toàn bộ các mẫu thuộc phân khúc cao cấp này sẽ bị coi là outlier và bị xóa bỏ. Điều này khiến mô hình không được huấn luyện trên phân khúc giá cao, dẫn đến việc mô hình mất hoàn toàn khả năng dự báo khi người dùng nhập thông tin biệt thự ở bước ứng dụng thực tế.
    *   Chọn hệ số 3.0 giúp bảo toàn các đặc trưng của phân khúc cao cấp mà vẫn loại bỏ hiệu quả các nhiễu nhập liệu cực đoan.

---

### 2.2.10 Cell 10 (Code): Loại bỏ Outliers bằng phương pháp IQR (Hệ số nới lỏng 3.0)
*   **Mục đích:** Áp dụng phương pháp khoảng tứ phân vị với hệ số nới lỏng 3.0 để giữ lại biệt thự lớn và chỉ lọc bỏ các dị biệt cực đoan do gõ lỗi tin đăng.
*   **Mã nguồn thực hiện:**
    ```python
    def loc_iqr(data, cot, he_so=3.0):
        Q1 = data[cot].quantile(0.25)
        Q3 = data[cot].quantile(0.75)
        IQR = Q3 - Q1
        under_bound = Q1 - he_so * IQR
        upper_bound = Q3 + he_so * IQR
        return data[(data[cot] >= under_bound) & (data[cot] <= upper_bound)]
    ```
*   **Phân tích kỹ thuật:**
    *   Chạy phương án nới lỏng với hệ số `he_so=3.0` (quy tắc Outliers cực đại). Ngưỡng trên lúc này tăng lên đáng kể (ví dụ: diện tích lên tới hơn 200m², giá lên tới hơn 15 tỷ đồng vẫn được giữ lại). Cách tiếp cận này giúp mô hình giữ lại được các giao dịch giá trị lớn hợp pháp, chỉ loại bỏ các bản ghi ghi lỗi cú pháp đăng tin (ví dụ: diện tích gõ nhầm thành 9999m²).
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.8]**
    > *   *Tên hình:* Hình 2.8: Kích thước tập dữ liệu sau khi lọc Outliers bằng 2 phương pháp IQR.
    > *   *Mô tả:* Ảnh chụp so sánh số lượng dòng còn lại sau khi chạy Cell 8 (IQR 1.5) và Cell 10 (IQR 3.0) trên Colab.

---

### 2.2.11 Cell 11 (Code): Lựa chọn thuộc tính đầu vào và loại bỏ rò rỉ dữ liệu (Target Leakage)
*   **Mục đích:** Loại bỏ các thuộc tính không mang giá trị dự báo hoặc chứa thông tin rò rỉ trực tiếp từ biến mục tiêu để đảm bảo tính tổng quát hóa của mô hình học máy.
*   **Mã nguồn thực hiện:**
    ```python
    cot_bo = ['Ngày', 'Địa chỉ', 'Huyện', 'Giá/m2', 'Gia_m2_trieu']
    df_model = df.drop(columns=cot_bo).copy()
    print("Các cột còn lại để làm mô hình:")
    print(list(df_model.columns))
    ```
*   **Phân tích kỹ thuật:**
    *   `Ngày` và `Địa chỉ`: Có tính dị biệt quá lớn và không thể đưa trực tiếp vào mô hình toán học nếu không có xử lý ngôn ngữ tự nhiên chuyên sâu.
    *   `Huyện`: Thuộc tính này bị trùng lặp thông tin với cột `Quận` (dữ liệu thô phân bổ địa giới hành chính không nhất quán). Nhóm quyết định chỉ giữ lại cột `Quận` để đồng nhất phân loại hành chính cấp 2 của Thủ đô Hà Nội.
    *   `Giá/m2` và `Gia_m2_trieu` (đơn giá): Đây là lỗi **Target Leakage (Rò rỉ dữ liệu)** cực kỳ nguy hiểm. Nếu giữ lại đơn giá, mô hình học máy chỉ cần thực hiện phép nhân đơn giản `Đơn giá * Diện tích` để ra kết quả tổng giá với sai số bằng 0. Tuy nhiên, khi triển khai ứng dụng thực tế, người dùng nhập nhà mới sẽ không bao giờ biết trước đơn giá/m² là bao nhiêu. Việc giữ lại các cột này sẽ làm mô hình bị ảo tưởng hiệu năng (overfitting tuyệt đối) trên tập train nhưng hoàn toàn bất lực trong thực tế.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.9]**
    > *   *Tên hình:* Hình 2.9: Danh sách các cột thuộc tính được chọn để huấn luyện mô hình sau khi loại bỏ rò rỉ dữ liệu.
    > *   *Mô tả:* Ảnh chụp danh sách các cột in ra từ Cell 11 trên màn hình Colab (chỉ còn lại: Diện tích, Số phòng ngủ, Quận, Loại hình nhà ở, Giấy tờ pháp lý, Tong_gia_ty).

---

### 2.2.12 Cell 12 (Code): Phân tích tương quan tuyến tính Pearson
*   **Mục đích:** Đo lường sức mạnh và chiều hướng của mối quan hệ tuyến tính giữa các biến số liên tục (`Diện tích`, `Số phòng ngủ`) đối với biến mục tiêu (`Tong_gia_ty`).
*   **Mã nguồn thực hiện:**
    ```python
    cot_so = ['Diện tích', 'Số phòng ngủ', 'Tong_gia_ty']
    corr = df_model[cot_so].corr()
    print(corr.round(2))
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Ma trận tương quan Pearson')
    plt.show()
    ```
*   **Phân tích kỹ thuật:**
    *   Hệ số tương quan Pearson có giá trị nằm trong khoảng $[-1, 1]$. Giá trị gần $1$ thể hiện tương quan thuận mạnh, gần $-1$ thể hiện tương quan nghịch mạnh, và gần $0$ thể hiện không có mối quan hệ tuyến tính.
    *   Biểu đồ nhiệt **Heatmap** giúp quan sát nhanh các hệ số này qua màu sắc. Kết quả phân tích chỉ ra cột `Diện tích` có hệ số tương quan thuận lớn nhất với `Tong_gia_ty` (thường $> 0.6$), chứng minh diện tích là thuộc tính quyết định nhất đến giá trị bất động sản. `Số phòng ngủ` cũng có tương quan thuận nhưng ở mức độ vừa phải hơn.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.10]**
    > *   *Tên hình:* Hình 2.10: Ma trận tương quan Pearson giữa diện tích, số phòng ngủ và tổng giá nhà.
    > *   *Mô tả:* Ảnh chụp biểu đồ nhiệt Heatmap sinh ra từ Cell 12 trên giao diện Google Colab.

---

### 2.2.13 Cell 13 (Code): Mã hóa biến phân loại bằng kỹ thuật One-Hot Encoding
*   **Mục đích:** Chuyển đổi các biến danh mục chữ (`Quận`, `Loại hình nhà ở`, `Giấy tờ pháp lý`) sang các cột số nhị phân (0 hoặc 1) để đưa vào các thuật toán học máy, đồng thời ngăn chặn lỗi bẫy đa cộng tuyến.
*   **Mã nguồn thực hiện:**
    ```python
    cot_chu = ['Quận', 'Loại hình nhà ở', 'Giấy tờ pháp lý']
    # drop_first=True giúp loại bỏ 1 cột cơ sở để tránh đa cộng tuyến
    df_encoded = pd.get_dummies(df_model, columns=cot_chu, drop_first=True)
    # Chuyển đổi True/False thành 1/0
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'bool':
            df_encoded[col] = df_encoded[col].astype(int)
    ```
*   **Phân tích kỹ thuật:**
    *   Các mô hình toán học của học máy không thể đọc trực tiếp các chuỗi ký tự như "Quận Cầu Giấy" hay "Sổ đỏ/Sổ hồng". Kỹ thuật One-Hot Encoding biến mỗi giá trị phân loại duy nhất thành một cột độc lập.
    *   Tham số `drop_first=True` cực kỳ quan trọng trong thống kê học. Nó loại bỏ đi cột phân loại đầu tiên của mỗi nhóm (cột cơ sở). Việc bỏ bớt 1 cột giúp triệt tiêu hiện tượng đa cộng tuyến (multicollinearity), giúp cải thiện độ ổn định và khả năng hội tụ của các thuật toán hồi quy.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.11]**
    > *   *Tên hình:* Hình 2.11: Ma trận dữ liệu đặc trưng sau khi mã hóa One-Hot Encoding.
    > *   *Mô tả:* Ảnh chụp bảng dữ liệu hiển thị các cột mới dạng nhị phân 0 và 1 từ Cell 13.

---

### 2.2.14 Cell 14 (Code): Xuất bản dữ liệu sạch ra tệp CSV
*   **Mục đích:** Lưu trữ toàn bộ kết quả của quá trình tiền xử lý ra một file CSV sạch để làm đầu vào trực tiếp cho bước huấn luyện mô hình nâng cao.
*   **Mã nguồn thực hiện:**
    ```python
    df_encoded.to_csv('housing_da_tien_xu_ly.csv', index=False)
    print("Đã lưu xong. Kích thước bộ dữ liệu sạch:", df_encoded.shape)
    print("Số feature (chưa tính target):", df_encoded.shape[1] - 1)
    print("Target: Tong_gia_ty")
    ```
*   **Phân tích kỹ thuật:**
    *   Tệp `housing_da_tien_xu_ly.csv` được ghi xuống ổ đĩa cục bộ của Google Colab (và được đổi tên thành `data_clean.csv` trong các thư mục huấn luyện). 
    *   Việc chỉ định `index=False` ngăn không cho Pandas tự động chèn thêm một cột số thứ tự không tên vào file CSV mới, giúp cấu trúc file đầu ra luôn gọn gàng. Kích thước dòng và cột in ra ở log cuối cùng là thước đo kiểm chứng quy trình tiền xử lý đã hoàn tất thành công.
*   **Vị trí chèn hình minh họa:**
    > [!NOTE]
    > **[YÊU CẦU CHÈN HÌNH 2.12]**
    > *   *Tên hình:* Hình 2.12: Kết quả lưu file dữ liệu sạch thành công trên màn hình Google Colab.
    > *   *Mô tả:* Ảnh chụp log kết quả đầu ra của Cell 14, hiển thị kích thước ma trận dữ liệu cuối cùng và thông báo hoàn thành.
