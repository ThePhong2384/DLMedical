import pandas as pd

# 1. Đọc file đã xử lý
df_processed = pd.read_csv('train_processed.csv')

# 2. Danh sách tên bệnh (Dựa theo chuẩn bộ dữ liệu VinBigData)
class_names = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", 
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", 
    "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening", 
    "Pneumothorax", "Pulmonary fibrosis", "No finding"
]

# 3. Tính toán thống kê
# Lấy các cột từ class_0 đến class_14
class_cols = [f'class_{i}' for i in range(15)]
counts = df_processed[class_cols].sum()
percentages = (counts / len(df_processed) * 100).round(2)

# 4. Tạo bảng thống kê tổng hợp
summary_table = pd.DataFrame({
    'Class ID': range(15),
    'Tên bệnh ': class_names,
    'Số lượng mẫu': counts.values,
    'Tỷ lệ (%)': percentages.values
})

# 5. Thống kê về số lượng nhãn trên mỗi ảnh (Multi-label stats)
df_processed['label_count'] = df_processed[class_cols].sum(axis=1)
multi_label_summary = df_processed['label_count'].value_counts().sort_index()

print("BẢNG THỐNG KÊ CHI TIẾT CÁC LỚP BỆNH ")
print(summary_table.to_string(index=False))
print("\n======= THỐNG KÊ ĐA NHÃN (MULTI-LABEL) =======")
for labels, images in multi_label_summary.items():
    print(f"- Số ảnh có {labels} nhãn: {images} ảnh ({images/len(df_processed)*100:.2f}%)")