import os
import sys
import pickle
import numpy as np
import pandas as pd

# Hỗ trợ hiển thị tiếng Việt trong console Windows
sys.stdout.reconfigure(encoding='utf-8')

MODEL_PATH = os.path.join('Output', 'best_model.pkl')

# 1. ĐỌC MÔ HÌNH VÀ PARSE CÁC DANH SÁCH LỰA CHỌN TỪ FEATURE
if not os.path.exists(MODEL_PATH):
    print(f"LỖI: Không tìm thấy file mô hình tại '{MODEL_PATH}'.")
    print("Vui lòng chạy file 'train_model.py' trước để huấn luyện và lưu mô hình.")
    sys.exit(1)

with open(MODEL_PATH, 'rb') as f:
    saved_data = pickle.load(f)

pipeline = saved_data['pipeline']
features = saved_data['features']
model_name = saved_data['model_name']
target_mode = saved_data.get('target_mode', 'original')

# Phân tích các category từ danh sách feature để đưa vào Dropdown
districts = []
house_types = []
legals = []

for feat in features:
    # Tìm các đặc trưng gốc (không chứa ký tự tương tác 'x')
    if ' x ' not in feat:
        if feat.startswith('Quận_'):
            districts.append(feat.replace('Quận_', ''))
        elif feat.startswith('Loại hình nhà ở_'):
            house_types.append(feat.replace('Loại hình nhà ở_', ''))
        elif feat.startswith('Giấy tờ pháp lý_'):
            legals.append(feat.replace('Giấy tờ pháp lý_', ''))

# Sắp xếp danh sách
districts = sorted(list(set(districts)))
house_types = sorted(list(set(house_types)))
legals = sorted(list(set(legals)))

def predict_house_price(area, bedrooms, district, house_type, legal):
    """
    Tái tạo chính xác các bước Feature Engineering trên 1 dòng dữ liệu nhập vào
    và dự báo giá sử dụng Pipeline đã được huấn luyện.
    """
    # Khởi tạo từ điển chứa toàn bộ 207 features với giá trị 0
    input_dict = {feat: 0 for feat in features}
    
    # 1. Gán các đặc trưng liên tục gốc
    input_dict['Diện tích'] = float(area)
    input_dict['Số phòng ngủ'] = float(bedrooms)
    
    # 2. Dien_tich_moi_phong
    beds_safe = float(bedrooms) if float(bedrooms) > 0 else 1.0
    input_dict['Dien_tich_moi_phong'] = float(area) / beds_safe
    
    # 3. Binned Diện tích
    if float(area) < 35:
        input_dict['Nhóm diện tích_nhỏ'] = 1
    elif float(area) <= 50:
        input_dict['Nhóm diện tích_trung bình'] = 1
    else:
        input_dict['Nhóm diện tích_lớn'] = 1
        
    # 4. Binned Số phòng ngủ
    if float(bedrooms) <= 2:
        input_dict['Nhóm phòng ngủ_nhỏ'] = 1
    elif float(bedrooms) <= 4:
        input_dict['Nhóm phòng ngủ_trung bình'] = 1
    else:
        input_dict['Nhóm phòng ngủ_lớn'] = 1
        
    # 5. Thiết lập biến One-Hot
    dist_col = f"Quận_{district}"
    type_col = f"Loại hình nhà ở_{house_type}"
    legal_col = f"Giấy tờ pháp lý_{legal}"
    
    if dist_col in input_dict:
        input_dict[dist_col] = 1
    if type_col in input_dict:
        input_dict[type_col] = 1
    if legal_col in input_dict:
        input_dict[legal_col] = 1
        
    # 6. Thiết lập các Interaction Features
    # Tương tác Diện tích x Quận/Huyện
    int_dist_col = f"Diện tích x Quận_{district}"
    if int_dist_col in input_dict:
        input_dict[int_dist_col] = float(area)
        
    # Tương tác Loại hình x Quận/Huyện
    int_type_col = f"Loại hình nhà ở_{house_type} x Quận_{district}"
    if int_type_col in input_dict:
        input_dict[int_type_col] = 1
        
    # Tương tác Pháp lý x Quận/Huyện
    int_legal_col = f"Giấy tờ pháp lý_{legal} x Quận_{district}"
    if int_legal_col in input_dict:
        input_dict[int_legal_col] = 1
        
    # Chuyển đổi thành DataFrame với đúng thứ tự cột khi train
    input_df = pd.DataFrame([input_dict])[features]
    
    # Dự đoán
    pred_raw = pipeline.predict(input_df)[0]
    
    # Biến đổi ngược nếu mô hình chạy log target
    if target_mode == 'log':
        pred_price = np.expm1(pred_raw)
    else:
        pred_price = pred_raw
        
    return max(0.0, pred_price)

def format_price(ty_vnd):
    """
    Định dạng số tỷ đồng sang chuỗi đẹp (vd: 4.52 tỷ đồng -> 4 tỷ 520 triệu VNĐ)
    """
    if ty_vnd < 1:
        trieu = int(round(ty_vnd * 1000))
        return f"{trieu} triệu VNĐ"
    
    ty_nguyen = int(ty_vnd)
    le_trieu = int(round((ty_vnd - ty_nguyen) * 1000))
    if le_trieu > 0:
        return f"{ty_nguyen} tỷ {le_trieu} triệu VNĐ"
    return f"{ty_nguyen} tỷ VNĐ"


# 2. CHƯƠNG TRÌNH DẠNG DÒNG LỆNH (CLI FALLBACK)
def run_cli():
    print("=" * 60)
    print(" CHƯƠNG TRÌNH DỰ BÁO GIÁ NHÀ HÀ NỘI (CLI MODE)")
    print(f" Sử dụng mô hình: {model_name} (Target: {target_mode})")
    print("=" * 60)
    
    while True:
        try:
            # Nhập diện tích
            area_str = input("\nNhập diện tích căn nhà (m²): ").strip()
            if not area_str:
                break
            area = float(area_str)
            if area <= 0:
                print("Diện tích phải lớn hơn 0!")
                continue
                
            # Nhập số phòng ngủ
            bedrooms_str = input("Nhập số phòng ngủ: ").strip()
            bedrooms = float(bedrooms_str)
            if bedrooms < 0:
                print("Số phòng ngủ không được âm!")
                continue
            
            # Chọn Quận/Huyện
            print("\nDanh sách Quận/Huyện:")
            for idx, d in enumerate(districts):
                print(f" {idx + 1:2d}. {d}")
            dist_idx = int(input(f"Chọn số (1-{len(districts)}): ")) - 1
            if dist_idx < 0 or dist_idx >= len(districts):
                print("Lựa chọn không hợp lệ!")
                continue
            selected_district = districts[dist_idx]
            
            # Chọn loại hình nhà ở
            print("\nDanh sách Loại hình nhà ở:")
            for idx, h in enumerate(house_types):
                print(f" {idx + 1}. {h}")
            type_idx = int(input(f"Chọn số (1-{len(house_types)}): ")) - 1
            if type_idx < 0 or type_idx >= len(house_types):
                print("Lựa chọn không hợp lệ!")
                continue
            selected_type = house_types[type_idx]
            
            # Chọn giấy tờ pháp lý
            print("\nDanh sách Giấy tờ pháp lý:")
            for idx, l in enumerate(legals):
                print(f" {idx + 1}. {l}")
            legal_idx = int(input(f"Chọn số (1-{len(legals)}): ")) - 1
            if legal_idx < 0 or legal_idx >= len(legals):
                print("Lựa chọn không hợp lệ!")
                continue
            selected_legal = legals[legal_idx]
            
            # Tính toán dự báo
            price_ty = predict_house_price(area, bedrooms, selected_district, selected_type, selected_legal)
            print("\n" + "*" * 50)
            print(f" KẾT QUẢ DỰ BÁO:")
            print(f"  - Giá trị dự đoán: {price_ty:.4f} tỷ đồng")
            print(f"  - Quy đổi: {format_price(price_ty)}")
            print("*" * 50)
            
        except ValueError:
            print("Lỗi: Dữ liệu nhập vào phải là số!")
        except (KeyboardInterrupt, SystemExit):
            print("\nTạm biệt!")
            break
        
        cont = input("\nBạn có muốn tiếp tục dự báo căn khác? (c/k): ").strip().lower()
        if cont != 'c' and cont != 'y':
            print("Tạm biệt!")
            break


# 3. CHƯƠNG TRÌNH GIAO DIỆN ĐỒ HỌA (GUI MODE)
try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    
    class HousePricePredictorGUI:
        def __init__(self, root):
            self.root = root
            self.root.title("Dự báo Giá nhà Hà Nội - Nhóm Khai phá Dữ liệu")
            self.root.geometry("620x550")
            self.root.resizable(False, False)
            
            # Thiết lập theme / style
            self.style = ttk.Style()
            self.style.theme_use('clam')
            
            # Custom Colors
            self.PRIMARY_COLOR = "#1e3d59" # Dark Blue
            self.ACCENT_COLOR = "#ff6e40"  # Coral
            self.BG_COLOR = "#f5f0e1"      # Cream
            self.TEXT_COLOR = "#1e3d59"
            
            self.root.configure(bg=self.BG_COLOR)
            
            # Header Frame
            header_frame = tk.Frame(root, bg=self.PRIMARY_COLOR, height=70)
            header_frame.pack(fill="x", side="top")
            
            header_label = tk.Label(
                header_frame, 
                text="DỰ BÁO GIÁ NHÀ HÀ NỘI (BẢN CẢI TIẾN)", 
                fg="white", 
                bg=self.PRIMARY_COLOR,
                font=("Helvetica", 14, "bold")
            )
            header_label.pack(pady=10)
            
            model_info_label = tk.Label(
                header_frame, 
                text=f"Mô hình: {model_name} | Target: {target_mode}", 
                fg="#ffc107", 
                bg=self.PRIMARY_COLOR,
                font=("Helvetica", 9, "italic")
            )
            model_info_label.pack(pady=(0, 5))
            
            # Main Form Frame
            form_frame = tk.Frame(root, bg=self.BG_COLOR, padx=25, pady=20)
            form_frame.pack(fill="both", expand=True)
            
            # Grid layout for inputs
            # 1. Diện tích
            lbl_area = tk.Label(form_frame, text="Diện tích căn nhà (m²):", bg=self.BG_COLOR, fg=self.TEXT_COLOR, font=("Helvetica", 10, "bold"))
            lbl_area.grid(row=0, column=0, sticky="w", pady=10)
            
            self.entry_area = ttk.Entry(form_frame, font=("Helvetica", 10))
            self.entry_area.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=10)
            self.entry_area.insert(0, "50.0") # mặc định
            
            # 2. Số phòng ngủ
            lbl_beds = tk.Label(form_frame, text="Số phòng ngủ:", bg=self.BG_COLOR, fg=self.TEXT_COLOR, font=("Helvetica", 10, "bold"))
            lbl_beds.grid(row=1, column=0, sticky="w", pady=10)
            
            self.spin_beds = ttk.Spinbox(form_frame, from_=1, to=20, increment=1, font=("Helvetica", 10))
            self.spin_beds.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=10)
            self.spin_beds.set(3) # mặc định
            
            # 3. Quận/Huyện
            lbl_dist = tk.Label(form_frame, text="Chọn Quận / Huyện:", bg=self.BG_COLOR, fg=self.TEXT_COLOR, font=("Helvetica", 10, "bold"))
            lbl_dist.grid(row=2, column=0, sticky="w", pady=10)
            
            self.combo_dist = ttk.Combobox(form_frame, values=districts, state="readonly", font=("Helvetica", 10))
            self.combo_dist.grid(row=2, column=1, sticky="ew", padx=(10, 0), pady=10)
            # Chọn quận đầu tiên làm mặc định
            if "Quận Cầu Giấy" in districts:
                self.combo_dist.set("Quận Cầu Giấy")
            else:
                self.combo_dist.current(0)
                
            # 4. Loại hình nhà ở
            lbl_type = tk.Label(form_frame, text="Loại hình nhà ở:", bg=self.BG_COLOR, fg=self.TEXT_COLOR, font=("Helvetica", 10, "bold"))
            lbl_type.grid(row=3, column=0, sticky="w", pady=10)
            
            self.combo_type = ttk.Combobox(form_frame, values=house_types, state="readonly", font=("Helvetica", 10))
            self.combo_type.grid(row=3, column=1, sticky="ew", padx=(10, 0), pady=10)
            self.combo_type.current(0)
            
            # 5. Giấy tờ pháp lý
            lbl_legal = tk.Label(form_frame, text="Giấy tờ pháp lý:", bg=self.BG_COLOR, fg=self.TEXT_COLOR, font=("Helvetica", 10, "bold"))
            lbl_legal.grid(row=4, column=0, sticky="w", pady=10)
            
            self.combo_legal = ttk.Combobox(form_frame, values=legals, state="readonly", font=("Helvetica", 10))
            self.combo_legal.grid(row=4, column=1, sticky="ew", padx=(10, 0), pady=10)
            self.combo_legal.current(0)
            
            # Thiết lập để cột entry giãn nở đều
            form_frame.columnconfigure(1, weight=1)
            
            # Buttons Frame
            btn_frame = tk.Frame(form_frame, bg=self.BG_COLOR)
            btn_frame.grid(row=5, column=0, columnspan=2, pady=20)
            
            # Button style
            self.style.configure('Predict.TButton', font=('Helvetica', 11, 'bold'), background=self.ACCENT_COLOR, foreground='black')
            self.style.configure('Reset.TButton', font=('Helvetica', 10), background='#ccc')
            
            btn_predict = ttk.Button(btn_frame, text="DỰ BÁO GIÁ", style='Predict.TButton', command=self.perform_prediction)
            btn_predict.pack(side="left", padx=15)
            
            btn_reset = ttk.Button(btn_frame, text="Nhập lại", style='Reset.TButton', command=self.reset_fields)
            btn_reset.pack(side="left", padx=15)
            
            # Result Frame
            self.result_frame = tk.LabelFrame(
                form_frame, 
                text=" Kết quả dự báo của mô hình cải tiến ", 
                bg=self.BG_COLOR, 
                fg=self.PRIMARY_COLOR, 
                font=("Helvetica", 10, "bold"),
                padx=15,
                pady=15
            )
            self.result_frame.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(10, 0))
            
            self.lbl_result_ty = tk.Label(
                self.result_frame, 
                text="--- tỷ đồng", 
                bg=self.BG_COLOR, 
                fg="#d9534f", 
                font=("Helvetica", 16, "bold")
            )
            self.lbl_result_ty.pack()
            
            self.lbl_result_vn = tk.Label(
                self.result_frame, 
                text="Vui lòng nhấn nút 'DỰ BÁO GIÁ' sau khi điền thông tin", 
                bg=self.BG_COLOR, 
                fg="#555", 
                font=("Helvetica", 10, "italic")
            )
            self.lbl_result_vn.pack(pady=(5, 0))
            
        def perform_prediction(self):
            try:
                area_val = self.entry_area.get().strip()
                beds_val = self.spin_beds.get().strip()
                
                if not area_val:
                    messagebox.showerror("Lỗi nhập liệu", "Vui lòng nhập diện tích căn nhà!")
                    return
                
                area = float(area_val)
                if area <= 0:
                    messagebox.showerror("Lỗi nhập liệu", "Diện tích căn nhà phải lớn hơn 0!")
                    return
                    
                beds = float(beds_val)
                if beds < 0:
                    messagebox.showerror("Lỗi nhập liệu", "Số phòng ngủ không được âm!")
                    return
                
                district = self.combo_dist.get()
                house_type = self.combo_type.get()
                legal = self.combo_legal.get()
                
                # Gọi hàm dự báo
                price_ty = predict_house_price(area, beds, district, house_type, legal)
                
                # Hiển thị kết quả lên GUI
                self.lbl_result_ty.configure(text=f"{price_ty:.4f} tỷ đồng", fg="#d9534f")
                self.lbl_result_vn.configure(text=f"Quy đổi: {format_price(price_ty)}", fg=self.PRIMARY_COLOR, font=("Helvetica", 11, "bold"))
                
            except ValueError:
                messagebox.showerror("Lỗi nhập liệu", "Diện tích và Số phòng ngủ phải là giá trị số hợp lệ!")
                
        def reset_fields(self):
            self.entry_area.delete(0, tk.END)
            self.entry_area.insert(0, "50.0")
            self.spin_beds.set(3)
            if "Quận Cầu Giấy" in districts:
                self.combo_dist.set("Quận Cầu Giấy")
            else:
                self.combo_dist.current(0)
            self.combo_type.current(0)
            self.combo_legal.current(0)
            
            self.lbl_result_ty.configure(text="--- tỷ đồng", fg="#999")
            self.lbl_result_vn.configure(text="Vui lòng nhấn nút 'DỰ BÁO GIÁ' sau khi điền thông tin", fg="#555", font=("Helvetica", 10, "italic"))

    def run_gui():
        root = tk.Tk()
        app = HousePricePredictorGUI(root)
        root.mainloop()

except ImportError:
    print("Cảnh báo: Không thể import thư viện đồ họa tkinter (do chạy trong môi trường không hỗ trợ GUI).")
    print("Chuyển sang chế độ dòng lệnh (CLI)...\n")
    run_gui = run_cli

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == '--cli':
        run_cli()
    else:
        try:
            import tkinter as tk
            root = tk.Tk()
            root.destroy()
            run_gui()
        except Exception as e:
            print(f"Lỗi khởi tạo đồ họa: {e}")
            print("Chuyển sang chạy CLI...\n")
            run_cli()
