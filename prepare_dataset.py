import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split

# -----------------------------
# PATHS
# -----------------------------
csv_path = "dataset/train.csv"
image_folder = "dataset/train_images"

train_path = "dataset/train"
val_path = "dataset/val"

# Create folders
for path in [train_path, val_path]:
    os.makedirs(os.path.join(path, "No_DR"), exist_ok=True)
    os.makedirs(os.path.join(path, "DR"), exist_ok=True)

# -----------------------------
# LOAD CSV
# -----------------------------
data = pd.read_csv(csv_path)

# Convert labels: 0 = No_DR, 1–4 = DR
data['label'] = data['diagnosis'].apply(lambda x: "No_DR" if x == 0 else "DR")

# -----------------------------
# TRAIN / VAL SPLIT
# -----------------------------
train_df, val_df = train_test_split(
    data,
    test_size=0.2,
    stratify=data['label'],
    random_state=42
)

print("Train size:", len(train_df))
print("Val size:", len(val_df))

# -----------------------------
# COPY FUNCTION (FAST)
# -----------------------------
def copy_images(df, target_path):
    for _, row in df.iterrows():
        img_name = row['id_code'] + ".png"
        label = row['label']

        src = os.path.join(image_folder, img_name)
        dst = os.path.join(target_path, label, img_name)

        if os.path.exists(src):
            shutil.copy2(src, dst)  # faster + keeps metadata

# -----------------------------
# EXECUTE
# -----------------------------
print("Copying training images...")
copy_images(train_df, train_path)

print("Copying validation images...")
copy_images(val_df, val_path)

print("\n✅ Dataset Ready: train/ and val/ created!")