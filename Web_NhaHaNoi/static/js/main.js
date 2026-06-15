// Client-side interactions for Web_NhaHaNoi

// Hàm định dạng giá tiền bằng Javascript đồng bộ với backend Python
function formatPriceJS(tyVnd) {
    if (tyVnd < 1) {
        const trieu = Math.round(tyVnd * 1000);
        return `${trieu} triệu VNĐ`;
    }
    const tyNguyen = Math.floor(tyVnd);
    const leTrieu = Math.round((tyVnd - tyNguyen) * 1000);
    
    if (leTrieu >= 1000) {
        return `${tyNguyen + 1} tỷ VNĐ`;
    }
    if (leTrieu > 0) {
        return `${tyNguyen} tỷ ${leTrieu} triệu VNĐ`;
    }
    return `${tyNguyen} tỷ VNĐ`;
}

// Hàm chạy hiệu ứng số tăng dần sử dụng requestAnimationFrame
function animateValue(start, end, duration, onUpdate, onComplete) {
    const startTime = performance.now();
    
    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        
        // Easing: easeOutQuad (chạy nhanh lúc đầu và chậm dần về sau)
        const ease = progress * (2 - progress);
        
        const currentValue = start + (end - start) * ease;
        onUpdate(currentValue);
        
        if (progress < 1) {
            requestAnimationFrame(update);
        } else {
            if (onComplete) onComplete();
        }
    }
    
    requestAnimationFrame(update);
}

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
                    // Khởi tạo các giá trị hiển thị ban đầu
                    resultTy.textContent = '0.0000 tỷ đồng';
                    resultText.textContent = 'Quy đổi: 0 triệu VNĐ';
                    resultMeta.textContent = `(Sử dụng mô hình: ${data.model_used})`;
                    resultBox.style.display = 'block';
                    
                    // Hiệu ứng cuộn nhẹ xuống vùng kết quả
                    resultBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                    
                    // Kích hoạt hiệu ứng chạy số trong 1.2 giây
                    animateValue(0, data.price_ty, 1200, 
                        (currentVal) => {
                            resultTy.textContent = `${currentVal.toFixed(4)} tỷ đồng`;
                            resultText.textContent = `Quy đổi: ${formatPriceJS(currentVal)}`;
                        }, 
                        () => {
                            // Đảm bảo con số cuối cùng khớp chính xác tuyệt đối với phản hồi từ backend
                            resultTy.textContent = `${data.price_ty.toFixed(4)} tỷ đồng`;
                            resultText.textContent = `Quy đổi: ${data.formatted_price}`;
                        }
                    );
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
