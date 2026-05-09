import cv2
import os
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# --- CẤU HÌNH ---
INPUT_DIR = r'D:\DATN\code\train'  # Thư mục chứa ảnh .png
OUTPUT_DIR = r'D:\DATN\code\resize_clahe_512' 
IMG_SIZE = 512

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def process_single_image(img_id):
    # Tìm file .png
    input_path = os.path.join(INPUT_DIR, f"{img_id}.png")
    output_path = os.path.join(OUTPUT_DIR, f"{img_id}.png")
    
    if os.path.exists(output_path) or not os.path.exists(input_path):
        return

    # 1. Đọc ảnh
    img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return

    # 2. PAD IMAGE (Giữ tỷ lệ khung hình)
    h, w = img.shape[:2]
    # Tính toán padding
    if h > w:
        pad_width = (h - w) // 2
        img_padded = cv2.copyMakeBorder(img, 0, 0, pad_width, pad_width, cv2.BORDER_CONSTANT, value=0)
    else:
        pad_height = (w - h) // 2
        img_padded = cv2.copyMakeBorder(img, pad_height, pad_height, 0, 0, cv2.BORDER_CONSTANT, value=0)

    # 3. Resize về 512x512
    img_res = cv2.resize(img_padded, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # 4. Áp dụng CLAHE (Tăng tương phản)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_res)

    # 5. Lưu ảnh (PNG nén không mất dữ liệu)
    cv2.imwrite(output_path, img_clahe)

if __name__ == "__main__":
    df = pd.read_csv('train_processed.csv')
    image_ids = df['image_id'].unique()

    print(f"🚀 Đang xử lý {len(image_ids)} ảnh bằng đa nhân CPU...")
    
    # Chạy đa nhân để tăng tốc độ gấp 4-8 lần
    with ProcessPoolExecutor() as executor:
        list(tqdm(executor.map(process_single_image, image_ids), total=len(image_ids)))

    print(f"✅ Đã xong! Kiểm tra ảnh tại: {OUTPUT_DIR}")