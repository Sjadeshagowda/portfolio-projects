import sys
import os

print("--- DIAGNOSTIC START ---")
print(f"Python Executable: {sys.executable}")
print(f"CWD: {os.getcwd()}")
print(f"Path: {sys.path}")

try:
    import torch
    print(f"Torch Version: {torch.__version__}")
    print(f"Torch File: {torch.__file__}")
except ImportError as e:
    print(f"ERROR: Could not import torch: {e}")

try:
    import streamlit
    print(f"Streamlit Version: {streamlit.__version__}")
except ImportError as e:
    print(f"ERROR: Could not import streamlit: {e}")
print("--- DIAGNOSTIC END ---")
