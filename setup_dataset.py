import zipfile
import os
import shutil

zip_path = r"C:\Users\SHARATH BHOOPAL\Downloads\Buffalo and Cattle Identifier.v1i.folder.zip"
extract_path = "dataset_extracted"
final_dataset_path = "dataset"

def setup_dataset():
    # 1. Extract
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
        
    # 2. Reorganize
    # We want: dataset/BreedName/image.jpg
    # The zip likely has: dataset_extracted/train/BreedName/image.jpg
    
    if os.path.exists(final_dataset_path):
        print(f"Cleaning up old {final_dataset_path}...")
        shutil.rmtree(final_dataset_path)
    os.makedirs(final_dataset_path)
    
    print("Reorganizing images...")
    # Walk through extracted folder
    for root, dirs, files in os.walk(extract_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                # Get breed name from parent folder name
                breed_name = os.path.basename(root)
                
                # Skip if it's just 'train' or 'test' (in case structure is flat)
                if breed_name in ['train', 'test', 'valid']:
                    continue
                    
                # Create breed folder in final dataset
                breed_dir = os.path.join(final_dataset_path, breed_name)
                os.makedirs(breed_dir, exist_ok=True)
                
                # Copy file
                src = os.path.join(root, file)
                dst = os.path.join(breed_dir, file)
                shutil.copy2(src, dst)
                
    print("Done! Dataset is ready in 'dataset/' folder.")
    
    # List breeds found
    breeds = os.listdir(final_dataset_path)
    print(f"Found {len(breeds)} breeds: {breeds}")

if __name__ == "__main__":
    setup_dataset()
