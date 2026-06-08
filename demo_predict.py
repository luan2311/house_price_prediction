import os
import sys
import pickle
import numpy as np
import pandas as pd
import warnings

# Tắt các cảnh báo không cần thiết
warnings.filterwarnings('ignore')

# Hỗ trợ hiển thị tiếng Việt trên terminal Windows
sys.stdout.reconfigure(encoding='utf-8')

# Import các cấu hình và mô-đun dùng chung từ src package
from src.config import OUTPUT_DIR
from src.feature_engineering import reconstruct_features_for_row
from src.model_pipelines import predict_with_packaged_model

MODEL_PATH = os.path.join(OUTPUT_DIR, 'best_model.pkl')

# 1. ĐỌC MÔ HÌNH VÀ CÁC THUỘC TÍNH PHÂN LOẠI
if not os.path.exists(MODEL_PATH):
    print(f"LỖI: Không tìm thấy file mô hình tại '{MODEL_PATH}'.")
    print("Vui lòng chạy file 'train_model.py' trước để huấn luyện và lưu mô hình.")
    sys.exit(1)

with open(MODEL_PATH, 'rb') as f:
    saved_data = pickle.load(f)

features = saved_data['features']

# Phân tích danh sách đặc trưng phân loại để tạo Dropdown chọn
districts = []
house_types = []
legals = []

for feat in features:
    if ' x ' not in feat:
        if feat.startswith('Quận_'):
            districts.append(feat.replace('Quận_', ''))
        elif feat.startswith('Loại hình nhà ở_'):
            house_types.append(feat.replace('Loại hình nhà ở_', ''))
        elif feat.startswith('Giấy tờ pháp lý_'):
            legals.append(feat.replace('Giấy tờ pháp lý_', ''))

districts = sorted(list(set(districts)))
house_types = sorted(list(set(house_types)))
legals = sorted(list(set(legals)))

def predict_house_price(area, bedrooms, district, house_type, legal, use_r2_mode=False):
    """
    Tái tạo đặc trưng và dự báo giá sử dụng mô-đun nghiệp vụ đã tách biệt.
    """
    # Gọi hàm tái tạo đặc trưng từ mô-đun dùng chung
    input_df = reconstruct_features_for_row(area, bedrooms, district, house_type, legal, features)
    
    # Chọn gói mô hình tương ứng chế độ tối ưu
    model_pkg = saved_data['best_r2_rmse'] if use_r2_mode else saved_data['best_mae_mape']
    
    # Thực hiện dự báo qua hàm dùng chung
    price = predict_with_packaged_model(model_pkg, input_df)
    return price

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
    print("=" * 60)
    
    model_mae_name = saved_data['best_mae_mape']['model_name']
    model_r2_name = saved_data['best_r2_rmse']['model_name']
    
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
            
            # Chọn chế độ tối ưu
            print("\nChọn chế độ tối ưu:")
            print(f" 1. Tối ưu MAE/MAPE (Thực tế demo) - {model_mae_name}")
            print(f" 2. Tối ưu R2/RMSE (Nghiên cứu/Giải thích) - {model_r2_name}")
            mode_choice = input("Chọn số (1-2, mặc định 1): ").strip()
            use_r2 = (mode_choice == '2')
            
            # Tính toán dự báo
            price_ty = predict_house_price(area, bedrooms, selected_district, selected_type, selected_legal, use_r2_mode=use_r2)
            selected_pkg = saved_data['best_r2_rmse'] if use_r2 else saved_data['best_mae_mape']
            
            print("\n" + "*" * 50)
            print(f" KẾT QUẢ DỰ BÁO (Sử dụng mô hình: {selected_pkg['model_name']}):")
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
            self.root.geometry("620x580")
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
                text="Bộ đôi mô hình tối ưu đã sẵn sàng (MAE/MAPE và R2/RMSE)", 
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

            # 6. Chế độ tối ưu
            lbl_mode = tk.Label(form_frame, text="Chế độ tối ưu:", bg=self.BG_COLOR, fg=self.TEXT_COLOR, font=("Helvetica", 10, "bold"))
            lbl_mode.grid(row=5, column=0, sticky="w", pady=10)
            
            self.combo_mode = ttk.Combobox(form_frame, values=[
                "Tối ưu MAE/MAPE (Thực tế demo)", 
                "Tối ưu R2/RMSE (Nghiên cứu/Giải thích)"
            ], state="readonly", font=("Helvetica", 10))
            self.combo_mode.grid(row=5, column=1, sticky="ew", padx=(10, 0), pady=10)
            self.combo_mode.current(0)
            
            # Thiết lập để cột entry giãn nở đều
            form_frame.columnconfigure(1, weight=1)
            
            # Buttons Frame
            btn_frame = tk.Frame(form_frame, bg=self.BG_COLOR)
            btn_frame.grid(row=6, column=0, columnspan=2, pady=20)
            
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
            self.result_frame.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(10, 0))
            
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
                
                mode_str = self.combo_mode.get()
                use_r2 = "R2/RMSE" in mode_str
                
                # Gọi hàm dự báo
                price_ty = predict_house_price(area, beds, district, house_type, legal, use_r2_mode=use_r2)
                selected_pkg = saved_data['best_r2_rmse'] if use_r2 else saved_data['best_mae_mape']
                
                # Hiển thị kết quả lên GUI
                self.lbl_result_ty.configure(text=f"{price_ty:.4f} tỷ đồng", fg="#d9534f")
                self.lbl_result_vn.configure(
                    text=f"Quy đổi: {format_price(price_ty)}\n(Sử dụng mô hình: {selected_pkg['model_name']})", 
                    fg=self.PRIMARY_COLOR, 
                    font=("Helvetica", 10, "bold")
                )
                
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
            self.combo_mode.current(0)
            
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
