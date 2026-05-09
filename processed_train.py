import pandas as pd
import os

# --- CẤU HÌNH ĐƯỜNG DẪN TRÊN MÁY TÍNH ---
# Nếu file train.csv nằm cùng thư mục với file .py này:
input_path = r'D:\DATN\code\train.csv' 
output_path = r'D:\DATN\code\train_processed.csv'

def create_hard_csv():
    # 1. Kiểm tra file tồn tại
    if not os.path.exists(input_path):
        print(f"❌ Lỗi: Không tìm thấy file '{input_path}' trong thư mục này!")
        return

    print("⏳ Đang đọc dữ liệu từ ổ cứng...")
    df = pd.read_csv(input_path)

    # 2. Xử lý Majority Voting (>= 2 bác sĩ đồng ý)
    # Gom nhóm và đếm số lượng bác sĩ duy nhất cho mỗi nhãn trên mỗi ảnh
    votes = df.groupby(['image_id', 'class_id'])['rad_id'].nunique().reset_index(name='vote_count')
    df_voted = votes[votes['vote_count'] >= 2].copy()

    # 3. Xử lý các ảnh 'No finding' (không có sự đồng thuận hoặc bác sĩ ghi 14)
    all_images = df['image_id'].unique()
    voted_images = df_voted['image_id'].unique()
    missing_images = set(all_images) - set(voted_images)
    
    missing_df = pd.DataFrame({
        'image_id': list(missing_images),
        'class_id': 14
    })

    # 4. Hợp nhất nhãn bệnh và nhãn bình thường
    df_final_labels = pd.concat([df_voted[['image_id', 'class_id']], missing_df], ignore_index=True)

    # 5. Chuyển sang ma trận đa nhãn (15,000 dòng x 16 cột)
    print("🚀 Đang biến đổi ma trận...")
    final_df = pd.crosstab(df_final_labels['image_id'], df_final_labels['class_id'])

    # Đảm bảo đủ các cột từ class_0 đến class_14
    for i in range(15):
        if i not in final_df.columns:
            final_df[i] = 0
    
    # Sắp xếp và đổi tên cột
    final_df = final_df[sorted(final_df.columns)]
    final_df.columns = [f'class_{i}' for i in range(15)]
    
    # Chuyển về dạng nhị phân 0/1
    final_df = (final_df > 0).astype(int).reset_index()

    # 6. Ghi file CSV cứng xuống ổ đĩa
    final_df.to_csv(output_path, index=False)
    
    print("-" * 40)
    print(f"✅ THÀNH CÔNG! File đã được lưu tại: {os.path.abspath(output_path)}")
    print(f"📊 Kích thước: {final_df.shape[0]} dòng x {final_df.shape[1]} cột")
    print("-" * 40)

if __name__ == "__main__":
    create_hard_csv()