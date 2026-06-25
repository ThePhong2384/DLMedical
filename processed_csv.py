import pandas as pd
import os

# đường dẫn
input_path = r'D:\DATN\code\data.csv' 
output_path = r'D:\DATN\code\data_processed.csv'

def create_hard_csv():
    # 1. Kiểm tra file tồn tại
    if not os.path.exists(input_path):
        print(f" Không tìm thấy file '{input_path}' trong thư mục này")
        return

    print("Đang đọc dữ liệu ")
    df = pd.read_csv(input_path)

    # 2. Xử lý Majority Voting (>= 2 bác sĩ đồng ý)
    votes = df.groupby(['image_id', 'class_id'])['rad_id'].nunique().reset_index(name='vote_count')
    df_voted = votes[votes['vote_count'] >= 2].copy()

    # 3. Xử lý các ảnh 'No finding' 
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
    print(" Đang biến đổi ma trận")
    final_df = pd.crosstab(df_final_labels['image_id'], df_final_labels['class_id'])

    # Đảm bảo đủ các cột từ class_0 đến class_14 ban đầu để không lỗi logic
    for i in range(15):
        if i not in final_df.columns:
            final_df[i] = 0
    
    # Sắp xếp và đổi tên cột sang class_0 ... class_14
    final_df = final_df[sorted(final_df.columns)]
    final_df.columns = [f'class_{i}' for i in range(15)]
    
    # Chuyển về dạng nhị phân 0/1
    final_df = (final_df > 0).astype(int).reset_index()

    #  LỌC GIỮ LẠI ĐÚNG 4 LỚP TỐI ƯU NHẤT (ĐÃ SỬA ĐỔI)
    print(" Đang lọc giữ lại 4 lớp bệnh lý ")
    target_classes = [
        'class_7',   # Lung opacity (Mờ phổi)
        'class_10',  # Pleural effusion (Tràn dịch màng phổi)
        'class_11',  # Pleural thickening (Dày màng phổi)
        'class_14'   # No finding (Không phát hiện bất thường)
    ]
    
    # Bước A: Chỉ lọc giữ lại các cột nhãn mong muốn
    final_df = final_df[['image_id'] + target_classes]
    
    # Bước B: Lọc bỏ những dòng bị trống nhãn (tổng bằng 0) do loại bỏ các bệnh cũ
    before_rows = len(final_df)
    final_df = final_df[final_df[target_classes].sum(axis=1) > 0].copy()
    after_rows = len(final_df)


    # 6. Ghi file CSV cứng xuống ổ đĩa
    final_df.to_csv(output_path, index=False)
    
    print("-" * 40)
    print(f" File đã được lưu tại: {os.path.abspath(output_path)}")
    print(f"Kích thước mới: {final_df.shape[0]} dòng x {final_df.shape[1]} cột (Gồm image_id + 4 nhãn)")
    print(f" Hệ thống đã tự động lọc bỏ {before_rows - after_rows} ảnh không liên quan.")
    print("-" * 40)

if __name__ == "__main__":
    create_hard_csv()