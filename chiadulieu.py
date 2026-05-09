import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import os

# 1. Cấu hình
INPUT_CSV = 'train_processed.csv'
OUTPUT_DIR = 'data_splits' # Thư mục để lưu các file sau khi chia

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 2. Đọc dữ liệu
df = pd.read_csv(INPUT_CSV)
X = df['image_id'].values
# Lấy toàn bộ 15 cột nhãn (class_0 đến class_14)
y = df[[f'class_{i}' for i in range(15)]].values

print(f"📊 Tổng số mẫu ban đầu: {len(df)}")

# ---------------------------------------------------------
# BƯỚC A: Chia 90% (Train+Val) và 10% (Test)
# ---------------------------------------------------------
msss_test = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
train_val_idx, test_idx = next(msss_test.split(X, y))

train_val_df = df.iloc[train_val_idx]
test_df = df.iloc[test_idx]

# ---------------------------------------------------------
# BƯỚC B: Chia 90% kia thành Train (80%) và Val (10%)
# Tỷ lệ test_size = 1/9 ~ 0.111 để lấy ra đúng 10% tổng số ban đầu
# ---------------------------------------------------------
X_train_val = train_val_df['image_id'].values
y_train_val = train_val_df[[f'class_{i}' for i in range(15)]].values

msss_val = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.111, random_state=42)
train_idx, val_idx = next(msss_val.split(X_train_val, y_train_val))

train_df = train_val_df.iloc[train_idx]
val_df = train_val_df.iloc[val_idx]

# 3. Lưu thành các file CSV riêng biệt
train_df.to_csv(os.path.join(OUTPUT_DIR, 'train.csv'), index=False)
val_df.to_csv(os.path.join(OUTPUT_DIR, 'val.csv'), index=False)
test_df.to_csv(os.path.join(OUTPUT_DIR, 'test.csv'), index=False)

# 4. Kiểm tra kết quả
print("-" * 30)
print(f"✅ Đã chia xong và lưu vào thư mục '{OUTPUT_DIR}':")
print(f"  - Train      : {len(train_df)} mẫu ({len(train_df)/len(df)*100:.1f}%)")
print(f"  - Validation : {len(val_df)} mẫu ({len(val_df)/len(df)*100:.1f}%)")
print(f"  - Test       : {len(test_df)} mẫu ({len(test_df)/len(df)*100:.1f}%)")
print("-" * 30)