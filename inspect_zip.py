import zipfile
import os

zip_path = r"C:\Users\SHARATH BHOOPAL\Downloads\Buffalo and Cattle Identifier.v1i.folder.zip"

try:
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        print(f"Inspecting {zip_path}...")
        # List first 20 files to get an idea of structure
        for i, name in enumerate(zip_ref.namelist()):
            if i > 20: break
            print(name)
except Exception as e:
    print(f"Error: {e}")
