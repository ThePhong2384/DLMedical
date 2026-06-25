import os
import shutil
import pandas as pd

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN 
# ==========================================
CSV_PATH = r'D:\DATN\code\data_splits_csv\test.csv'
SRC_IMG_DIR = r'D:\DATN\code\data'           # Thư mục gốc chứa toàn bộ ảnh kiểm thử

# Tách thành 2 thư mục đích khác nhau
DEST_DIR_2_BENH = r'D:\DATN\code\AnhDaPhanLoai\anh_dong_mac_2_benh'
DEST_DIR_3_BENH = r'D:\DATN\code\AnhDaPhanLoai\anh_dong_mac_3_benh'


# 2. ĐỌC FILE VÀ XÁC ĐỊNH ẢNH ĐỒNG MẮC

df = pd.read_csv(CSV_PATH)
disease_cols = ['class_7', 'class_10', 'class_11']

# Tính tổng số bệnh lý trên mỗi ảnh
df['disease_count'] = df[disease_cols].sum(axis=1)

# Lọc và đếm số lượng từng nhóm
df_2_benh = df[df['disease_count'] == 2]
df_3_benh = df[df['disease_count'] == 3]

total_images = len(df)
total_2_benh = len(df_2_benh)
total_3_benh = len(df_3_benh)
total_multi = total_2_benh + total_3_benh

print("="*50)
print(f"Tổng số bức ảnh vật lý trong tập Test: {total_images} ảnh")
print(f"Tổng số bức ảnh mang đồng thời >= 2 bệnh: {total_multi} ảnh")
print(f"   => Chi tiết: Có {total_2_benh} ca mắc 2 bệnh")
print(f"   => Chi tiết: Có {total_3_benh} ca mắc 3 bệnh")
print("="*50)


# 3. TRÍCH XUẤT VÀ LƯU TRỮ ẢNH VÀO 2 THƯ MỤC
# Khởi tạo 2 thư mục đích
os.makedirs(DEST_DIR_2_BENH, exist_ok=True)
os.makedirs(DEST_DIR_3_BENH, exist_ok=True)

print("\nBắt đầu sao chép ảnh phân loại vào 2 thư mục...")
count_copied_2 = 0
count_copied_3 = 0
not_found_count = 0

# Lấy tất cả ảnh có từ 2 bệnh trở lên để duyệt
multi_label_images = df[df['disease_count'] >= 2]

for index, row in multi_label_images.iterrows():
    img_name = f"{row['image_id']}.png" 
    src_path = os.path.join(SRC_IMG_DIR, img_name)
    
    # Kểm tra file gốc tồn tại
    if os.path.exists(src_path):
        # Dựa vào số bệnh để chọn thư mục lưu
        if row['disease_count'] == 2:
            dest_path = os.path.join(DEST_DIR_2_BENH, img_name)
            shutil.copy2(src_path, dest_path)
            count_copied_2 += 1
        elif row['disease_count'] == 3:
            dest_path = os.path.join(DEST_DIR_3_BENH, img_name)
            shutil.copy2(src_path, dest_path)
            count_copied_3 += 1
    else:
        not_found_count += 1

# Báo cáo kết quả
print("\n" + "="*50)
print("HOÀN THÀNH QUÁ TRÌNH TRÍCH XUẤT!")
print(f"Thành công: Đã sao chép {count_copied_2}/{total_2_benh} ảnh vào thư mục 2 bệnh.")
print(f"Thành công: Đã sao chép {count_copied_3}/{total_3_benh} ảnh vào thư mục 3 bệnh.")
if not_found_count > 0:
    print(f"Cảnh báo: Không tìm thấy {not_found_count} ảnh trên ổ cứng.")
print("="*50)