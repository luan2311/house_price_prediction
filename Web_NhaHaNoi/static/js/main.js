// Client-side interactions for Web_NhaHaNoi

document.addEventListener('DOMContentLoaded', function() {
    const predictForm = document.getElementById('predict-form');
    if (predictForm) {
        predictForm.addEventListener('submit', function(e) {
            e.preventDefault(); // Ngăn tải lại trang

            // Lấy các phần tử DOM hiển thị kết quả/lỗi
            const resultBox = document.getElementById('result-box');
            const errorBox = document.getElementById('error-box');
            const resultTy = document.getElementById('result-value-ty');
            const resultText = document.getElementById('result-value-text');
            const resultMeta = document.getElementById('result-meta');
            const submitBtn = document.getElementById('submit-btn');

            // Lấy dữ liệu từ các trường nhập liệu
            const area = parseFloat(document.getElementById('area').value);
            const bedrooms = parseFloat(document.getElementById('bedrooms').value);
            const district = document.getElementById('district').value;
            const house_type = document.getElementById('house_type').value;
            const legal = document.getElementById('legal').value;
            const mode = document.getElementById('mode').value;

            // 1. Kiểm tra tính hợp lệ dữ liệu (Validation)
            if (isNaN(area) || area <= 0) {
                showError('Diện tích căn nhà phải là một số lớn hơn 0!');
                return;
            }
            if (isNaN(bedrooms) || bedrooms < 0) {
                showError('Số phòng ngủ không được âm!');
                return;
            }

            // Ẩn các hộp cũ và hiển thị trạng thái đang xử lý
            resultBox.style.display = 'none';
            errorBox.style.display = 'none';
            submitBtn.disabled = true;
            submitBtn.textContent = 'Đang tính toán dự báo...';

            // 2. Gửi request POST dạng JSON tới backend Flask
            fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    area: area,
                    bedrooms: bedrooms,
                    district: district,
                    house_type: house_type,
                    legal: legal,
                    mode: mode
                })
            })
            .then(response => response.json())
            .then(data => {
                submitBtn.disabled = false;
                submitBtn.textContent = 'DỰ BÁO GIÁ';

                if (data.success) {
                    // Hiển thị kết quả thành công
                    resultTy.textContent = `${data.price_ty.toFixed(4)} tỷ đồng`;
                    resultText.textContent = `Quy đổi: ${data.formatted_price}`;
                    resultMeta.textContent = `(Sử dụng mô hình: ${data.model_used})`;
                    
                    resultBox.style.display = 'block';
                    // Hiệu ứng cuộn nhẹ xuống vùng hiển thị kết quả
                    resultBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                } else {
                    showError(`Lỗi hệ thống: ${data.error}`);
                }
            })
            .catch(error => {
                submitBtn.disabled = false;
                submitBtn.textContent = 'DỰ BÁO GIÁ';
                showError(`Không thể kết nối đến máy chủ: ${error.message}`);
            });

            function showError(msg) {
                errorBox.textContent = msg;
                errorBox.style.display = 'block';
                resultBox.style.display = 'none';
                submitBtn.disabled = false;
                submitBtn.textContent = 'DỰ BÁO GIÁ';
            }
        });
    }
});
