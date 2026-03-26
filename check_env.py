import sys
import os

print("Python Executable:", sys.executable)
print("Version:", sys.version)
print("CWD:", os.getcwd())
print("Path:", sys.path)

try:
    import torch
    print("Torch Version:", torch.__version__)
    print("Torch File:", torch.__file__)
except ImportError as e:
    print("Torch Import Error:", e)

try:
    import streamlit
    print("Streamlit File:", streamlit.__file__)
except ImportError as e:
    print("Streamlit Import Error:", e)