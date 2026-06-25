import os
import shutil
import pandas as pd


# 1. CẤU HÌNH ĐƯỜNG DẪN 

CSV_PATH = r'D:\DATN\code\data_splits_csv\test.csv'       # Đường dẫn tới file CSV chứa nhãn (VD: test.csv)
SRC_IMG_DIR = r'D:\DATN\code\data'              # Thư mục gốc đang chứa lộn xộn tất cả các ảnh
DEST_ROOT_DIR = r'D:\DATN\code\AnhDaPhanLoai'      # Nơi lưu 4 thư mục con đã phân loại

# Khai báo 4 lớp bệnh và tên thư mục cho dễ nhìn
CLASSES = ['class_7', 'class_10', 'class_11', 'class_14']
CLASS_NAMES = {
    'class_7': '1_Mo_Phoi',
    'class_10': '2_Tran_Dich',
    'class_11': '3_Day_Mang_Phoi',
    'class_14': '4_Khoe_Manh'
}

# 2. TẠO 4 THƯ MỤC CON

print(" Đang khởi tạo các thư mục")
for cls in CLASSES:
    folder_path = os.path.join(DEST_ROOT_DIR, CLASS_NAMES[cls])
    os.makedirs(folder_path, exist_ok=True) # Nếu thư mục có rồi thì không báo lỗi

# 3. ĐỌC CSV VÀ BẮT ĐẦU PHÂN LOẠI

print(" Bắt đầu quét file CSV và phân loại ảnh")
df = pd.read_csv(CSV_PATH)
count_copied = 0
not_found_count = 0

for index, row in df.iterrows():
    img_id = row['image_id']
    
    # Ghép thêm đuôi .png (hoặc .jpg tùy định dạng ảnh gốc của bạn)
    img_name = f"{img_id}.png" 
    src_path = os.path.join(SRC_IMG_DIR, img_name)
    
    # Kiểm tra xem ảnh có tồn tại trên ổ cứng không
    if not os.path.exists(src_path):
        not_found_count += 1
        continue

    # Kiểm tra xem ảnh này thuộc lớp nào trong 4 lớp đang xét
    for cls in CLASSES:
        if row[cls] == 1: # Nếu cột nhãn của lớp này mang giá trị 1 (Có bệnh)
            # Đường dẫn đích đến
            dest_path = os.path.join(DEST_ROOT_DIR, CLASS_NAMES[cls], img_name)
            
            # Copy file sang thư mục tương ứng
            shutil.copy2(src_path, dest_path)
            count_copied += 1

print("\n" + "="*40)
print(" HOÀN THÀNH PHÂN LOẠI!")
print(f" Tổng số lượt ảnh đã copy: {count_copied} ảnh.")
if not_found_count > 0:
    print(f" Có {not_found_count} ảnh có tên trong CSV nhưng không tìm thấy file trên ổ cứng.")
print("="*40)