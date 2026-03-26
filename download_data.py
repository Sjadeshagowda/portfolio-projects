import kagglehub
import shutil
import os

def download_and_setup():
    print("Downloading dataset from Kaggle...")
    try:
        # Download latest version
        path = kagglehub.dataset_download("jihoon6lee/cows-and-buffalo-computer-vision-dataset")
        print("Path to dataset files:", path)
        
        # Define our target directory
        target_base = os.path.join(os.getcwd(), "dataset")
        
        print(f"Inspecting downloaded files in {path}...")
        for root, dirs, files in os.walk(path):
            for name in dirs:
                print(f"Found directory: {name}")
                
        print("\nNOTE: I have downloaded the data to the cache.")
        print("I will now attempt to move relevant folders to our 'dataset' folder.")
        
        # We need to see the structure to know what to move. 
        # For now, I'll just print the path so we can inspect it in the next step
        # or the user can manually move it if the structure is complex.
        
    except Exception as e:
        print(f"Error downloading: {e}")

if __name__ == "__main__":
    download_and_setup()
