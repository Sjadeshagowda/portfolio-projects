import os
import re

# Read class names from dataset
dataset_path = r"c:\Users\SHARATH BHOOPAL\Desktop\miniproj\dataset"
dataset_breeds = set([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])

# Read breed info keys from app file
app_path = r"c:\Users\SHARATH BHOOPAL\Desktop\miniproj\cattle_yolo_app.py"
with open(app_path, "r", encoding="utf-8") as f:
    content = f.read()

# Extract keys from breed_info dictionary
# Looking for lines like "BreedName": {
matches = re.findall(r'"([a-zA-Z_]+)":\s*{', content)
app_breeds = set(matches)

# Compare
missing_in_app = dataset_breeds - app_breeds
missing_in_dataset = app_breeds - dataset_breeds

print(f"Breeds in Dataset: {len(dataset_breeds)}")
print(f"Breeds in App: {len(app_breeds)}")

if missing_in_app:
    print(f"Missing in App: {missing_in_app}")
else:
    print("All dataset breeds are in the App.")

if missing_in_dataset:
    print(f"Extra in App (not in dataset): {missing_in_dataset}")
