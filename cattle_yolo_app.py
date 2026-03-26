# cattlelens_app.py
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import time
import os
import hashlib
import time as _time
from pymongo import MongoClient
import sys
print(f"DEBUG: Python Executable: {sys.executable}")
print(f"DEBUG: Python Path: {sys.path}")

try:
    import torch
    print(f"DEBUG: Torch Version: {torch.__version__}")
except ImportError as e:
    print(f"DEBUG: Torch Import Failed: {e}")
    raise e

import torch.nn as nn
from torchvision import models, transforms
import textwrap

# ------------------------------------------------------
# PAGE CONFIG & PREMIUM CSS
# ------------------------------------------------------
st.set_page_config(
    page_title="CattleLens AI | Premium Breed Identification",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] { 
        font-family: 'Outfit', sans-serif; 
        color: #1e293b;
    }
    
    /* Main Background */
    .stApp { 
        background: linear-gradient(120deg, #fdfbfb 0%, #ebedee 100%); 
    }
    
    /* Headers */
    h1, h2, h3 { 
        font-weight: 700; 
        color: #0f172a; 
    }
    
    .main-header { 
        font-size: 3.5rem;
        background: linear-gradient(to right, #2563eb, #7c3aed);
        -webkit-background-clip: text; 
        -webkit-text-fill-color: transparent;
        text-align: center; 
        margin-bottom: 0.5rem; 
        padding-bottom: 1rem;
        font-weight: 800;
        letter-spacing: -1px;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.5);
        border-radius: 24px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.12);
    }
    
    /* Streamlit Containers */
    .css-1r6slb0, .stMarkdown, .stDataFrame {
        border-radius: 15px;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2);
    }
    
    .stButton>button:hover { 
        transform: translateY(-2px); 
        box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.3);
        background: linear-gradient(135deg, #1d4ed8 0%, #4338ca 100%);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] { 
        background-color: #ffffff; 
        border-right: 1px solid #f1f5f9;
    }
    
    /* Inputs */
    .stTextInput>div>div>input {
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        padding: 10px 12px;
    }
    .stTextInput>div>div>input:focus {
        border-color: #2563eb;
        box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.2);
    }
    
    /* Success/Error Messages */
    .stSuccess, .stError, .stInfo, .stWarning { 
        border-radius: 12px; 
        border: none; 
        box-shadow: 0 4px 6px rgba(0,0,0,0.05); 
    }
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------
# Simple in-memory collection to mimic pymongo Collection API
# (so offline mode code doesn't need many changes)
# ------------------------------------------------------
class InMemoryCollection:
    def __init__(self):
        self._data = []
        self._id_counter = 1

    def insert_one(self, doc):
        doc_copy = dict(doc)
        if "_id" not in doc_copy:
            doc_copy["_id"] = self._id_counter
            self._id_counter += 1
        self._data.append(doc_copy)
        return {"inserted_id": doc_copy["_id"]}

    def find_one(self, query):
        for d in self._data:
            match = True
            for k, v in query.items():
                # support ObjectId->str comparison if necessary (we store strings for user_id)
                if k not in d or d[k] != v:
                    match = False
                    break
            if match:
                return d
        return None

    def find(self, query=None):
        if not query:
            return list(self._data)
        results = []
        for d in self._data:
            match = True
            for k, v in query.items():
                if k not in d or d[k] != v:
                    match = False
                    break
            if match:
                results.append(d)
        return results

# ------------------------------------------------------
# DATABASE CONNECTION (Robust for MongoDB Compass)
# ------------------------------------------------------
# Default local Compass URI (no auth). If you configured username/password,
# replace with: "mongodb://username:password@localhost:27017/"
MONGO_URI = "mongodb://localhost:27017/"

DB_STATUS = False
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    # safer quick check
    client.admin.command("ping")
    db = client["cattleAI"]
    users_col = db["users"]
    predictions_col = db["predictions"]
    DB_STATUS = True
    # show small indicator in logs (not required)
    # print("MongoDB connected.")
except Exception as e:
    DB_STATUS = False
    users_col = InMemoryCollection()
    predictions_col = InMemoryCollection()
    st.warning(f"⚠️ MongoDB connection failed — running in Offline Mode. Error: {e}")

# ------------------------------------------------------
# MODEL LOADING
# ------------------------------------------------------
MODEL_PATH = "cattle_model.pth"
CLASS_NAMES_PATH = "class_names.txt"

@st.cache_resource(show_spinner=False)
def load_model_and_classes():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_NAMES_PATH):
        return None, None, device

    try:
        with open(CLASS_NAMES_PATH, "r") as f:
            class_names = [line.strip() for line in f if line.strip()]

        model = models.resnet18(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(class_names))

        state = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model, class_names, device
    except Exception as e:
        # return None so UI will show a fallback message
        st.error(f"Error loading model: {e}")
        return None, None, device

model, class_names, model_device = load_model_and_classes()

def is_human(image):
    """
    Placeholder for human detection.
    Currently always returns False to allow cattle detection to proceed.
    """
    return False

def ai_predict_breed(image: Image.Image):
    """Return (breed_name, confidence_percent). If model missing, returns fallback message."""
    if model is None or class_names is None:
        return "Model Not Found (Run train_model.py)", 0.0

    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(model_device)

    with torch.no_grad():
        output = model(input_batch)
        probs = torch.nn.functional.softmax(output[0], dim=0)
        confidence, index = torch.max(probs, 0)
    return class_names[index.item()], float(confidence.item() * 100.0)

# ------------------------------------------------------
# BREED INFO DATA
# ------------------------------------------------------
breed_info = {
    "Alambadi": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Grey / Dark Grey",
        "region": "Tamil Nadu",
        "lifespan": "15–20 yrs",
        "special_features": "Active, hardy, backward curving horns",
    },
    "Amritmahal": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Grey / White",
        "region": "Karnataka",
        "lifespan": "15–20 yrs",
        "special_features": "Famous for endurance, speed, and fiery temper",
    },
    "Banni": {
        "type": "Buffalo",
        "milk_yield": "2,000–3,000 L",
        "color": "Black",
        "region": "Gujarat (Kutch)",
        "lifespan": "15–18 yrs",
        "special_features": "Coiled horns, nocturnal grazer",
    },
    "Bargur": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Brown with white markings",
        "region": "Tamil Nadu",
        "lifespan": "15–20 yrs",
        "special_features": "Hill cattle, very agile and sure-footed",
    },
    "Bhadawari": {
        "type": "Buffalo",
        "milk_yield": "1,000–1,500 L",
        "color": "Copper / Light Black",
        "region": "Uttar Pradesh",
        "lifespan": "15–18 yrs",
        "special_features": "High butterfat content (up to 13%), copper body",
    },
    "Dangi": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "White with black/red spots",
        "region": "Maharashtra",
        "lifespan": "15–20 yrs",
        "special_features": "Oily skin, heavy rainfall tolerance",
    },
    "Deoni": {
        "type": "Cattle",
        "milk_yield": "800–1,200 L",
        "color": "Black and White spots",
        "region": "Maharashtra",
        "lifespan": "15–20 yrs",
        "special_features": "Drooping ears, prominent forehead",
    },
    "Gir": {
        "type": "Cattle",
        "milk_yield": "1,800–3,600 L",
        "color": "Reddish brown / white",
        "region": "Gujarat",
        "lifespan": "12–15 yrs",
        "special_features": "Drooping ears, large hump, convex forehead",
    },
    "Hallikar": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Dark Grey",
        "region": "Karnataka",
        "lifespan": "15–20 yrs",
        "special_features": "Long backward curving horns, strong legs",
    },
    "Hariana": {
        "type": "Cattle",
        "milk_yield": "1,000–1,500 L",
        "color": "White / Grey",
        "region": "Haryana",
        "lifespan": "15–20 yrs",
        "special_features": "Compact body, high shoulder, dual purpose",
    },
    "Jaffrabadi": {
        "type": "Buffalo",
        "milk_yield": "2,500–3,600 L",
        "color": "Black",
        "region": "Gujarat",
        "lifespan": "15–18 yrs",
        "special_features": "Massive body, heavy drooping horns",
    },
    "Kangayam": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Grey / White",
        "region": "Tamil Nadu",
        "lifespan": "15–20 yrs",
        "special_features": "Stout body, strong horns, eyes have dark rings",
    },
    "Kankrej": {
        "type": "Cattle",
        "milk_yield": "1,500–2,000 L",
        "color": "Silver Grey / Iron Grey",
        "region": "Gujarat",
        "lifespan": "15–20 yrs",
        "special_features": "Heaviest Indian breed, large lyre-shaped horns",
    },
    "Kasargod": {
        "type": "Cattle",
        "milk_yield": "Low",
        "color": "Black / Brown",
        "region": "Kerala",
        "lifespan": "12–15 yrs",
        "special_features": "Dwarf breed, high mineral efficiency",
    },
    "Kenkatha": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Grey / Black",
        "region": "Madhya Pradesh",
        "lifespan": "15–20 yrs",
        "special_features": "Short broad head, sturdy, thrives on poor feed",
    },
    "Kherigarh": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "White",
        "region": "Uttar Pradesh",
        "lifespan": "15–20 yrs",
        "special_features": "Active, good for light work, narrow face",
    },
    "Khillari": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Grey / White",
        "region": "Maharashtra",
        "lifespan": "15–20 yrs",
        "special_features": "Fast gait, aggressive temperament, long horns",
    },
    "Krishna_Valley": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Grey / White",
        "region": "Karnataka",
        "lifespan": "15–20 yrs",
        "special_features": "Massive body, loose skin, powerful draught",
    },
    "Malnad_gidda": {
        "type": "Cattle",
        "milk_yield": "Low",
        "color": "Black / Brown",
        "region": "Karnataka",
        "lifespan": "12–15 yrs",
        "special_features": "Small size, disease resistant, hill cattle",
    },
    "Mehsana": {
        "type": "Buffalo",
        "milk_yield": "1,800–2,500 L",
        "color": "Black",
        "region": "Gujarat",
        "lifespan": "15–18 yrs",
        "special_features": "Cross between Murrah and Surti, persistent milker",
    },
    "Murrah": {
        "type": "Buffalo",
        "milk_yield": "1,800–2,500 L",
        "color": "Jet Black",
        "region": "Haryana",
        "lifespan": "15–20 yrs",
        "special_features": "Tightly curved horns, massive body",
    },
    "Nagori": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "White",
        "region": "Rajasthan",
        "lifespan": "15–20 yrs",
        "special_features": "Agility, long narrow face, excellent trotter",
    },
    "Nagpuri": {
        "type": "Buffalo",
        "milk_yield": "1,000–1,500 L",
        "color": "Black",
        "region": "Maharashtra",
        "lifespan": "15–18 yrs",
        "special_features": "Long flat sword-shaped horns",
    },
    "Nili_Ravi": {
        "type": "Buffalo",
        "milk_yield": "1,800–2,500 L",
        "color": "Black with white markings",
        "region": "Punjab",
        "lifespan": "15–18 yrs",
        "special_features": "Wall eyes, white markings on forehead/legs",
    },
    "Nimari": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Red with white splashes",
        "region": "Madhya Pradesh",
        "lifespan": "15–20 yrs",
        "special_features": "Copper color, hard hooves, aggressive",
    },
    "Ongole": {
        "type": "Cattle",
        "milk_yield": "1,000–1,500 L",
        "color": "White",
        "region": "Andhra Pradesh",
        "lifespan": "15–20 yrs",
        "special_features": "Large muscular body, hump, disease resistant",
    },
    "Pulikulam": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Dark Grey",
        "region": "Tamil Nadu",
        "lifespan": "15–20 yrs",
        "special_features": "Jallikattu breed, agile, aggressive, backward horns",
    },
    "Rathi": {
        "type": "Cattle",
        "milk_yield": "1,500–2,500 L",
        "color": "Brown / White spots",
        "region": "Rajasthan",
        "lifespan": "15–20 yrs",
        "special_features": "Good milker in arid regions, medium size",
    },
    "Red_Sindhi": {
        "type": "Cattle",
        "milk_yield": "2,000–3,500 L",
        "color": "Deep Red",
        "region": "Pakistan / India",
        "lifespan": "15–20 yrs",
        "special_features": "Compact body, high milk yield, heat tolerant",
    },
    "Sahiwal": {
        "type": "Cattle",
        "milk_yield": "2,200–3,000 L",
        "color": "Reddish brown",
        "region": "Punjab",
        "lifespan": "12–15 yrs",
        "special_features": "Loose skin, short horns, lethargic temperament",
    },
    "Surti": {
        "type": "Buffalo",
        "milk_yield": "1,500–1,800 L",
        "color": "Black / Brown",
        "region": "Gujarat",
        "lifespan": "15–18 yrs",
        "special_features": "Sickle shaped horns, medium size, two white collars",
    },
    "Tharparkar": {
        "type": "Cattle",
        "milk_yield": "1,800–2,500 L",
        "color": "White / Grey",
        "region": "Rajasthan",
        "lifespan": "15–20 yrs",
        "special_features": "Heat tolerant, lyre horns, disease resistant",
    },
    "Toda": {
        "type": "Buffalo",
        "milk_yield": "500–800 L",
        "color": "Fawn / Ash Grey",
        "region": "Tamil Nadu (Nilgiris)",
        "lifespan": "15–18 yrs",
        "special_features": "Gregarious, crescent horns, thick hair coat",
    },
    "Umblachery": {
        "type": "Cattle",
        "milk_yield": "Low (Draught)",
        "color": "Grey / Black",
        "region": "Tamil Nadu",
        "lifespan": "15–20 yrs",
        "special_features": "Short stature, white tail switch, white socks",
    },
    "Vechur": {
        "type": "Cattle",
        "milk_yield": "500–800 L",
        "color": "Light Red / Black / White",
        "region": "Kerala",
        "lifespan": "12–15 yrs",
        "special_features": "Smallest cattle breed, high disease resistance",
    },
}

# ------------------------------------------------------
# AUTH (with simple SHA-256 hashing for portability)
# ------------------------------------------------------
def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def register_user(username: str, password: str):
    if not username or not password:
        return False, "Provide username and password."

    if DB_STATUS:
        if users_col.find_one({"username": username}):
            return False, "Username already exists!"
        users_col.insert_one({"username": username, "password": _hash_password(password)})
        return True, "Registered successfully!"
    else:
        # in-memory fallback
        if users_col.find_one({"username": username}):
            return False, "Username already exists (offline)!"
        users_col.insert_one({"username": username, "password": _hash_password(password)})
        return True, "Registered (Offline Mode)"

def login_user(username: str, password: str):
    if not username or not password:
        return False, None
    hashed = _hash_password(password)
    user = users_col.find_one({"username": username})
    if user and user.get("password") == hashed:
        # convert _id to string to store in session
        return True, str(user.get("_id"))
    return False, None

# ------------------------------------------------------
# UI – LOGIN PAGE
# ------------------------------------------------------
def login_page():
    st.markdown("<h1 class='main-header'>CattleLens AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #666;'>Advanced Breed Identification System</p>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
        with tab1:
            username = st.text_input("Username", key="l_user")
            password = st.text_input("Password", type="password", key="l_pass")
            if st.button("Login", key="login_btn"):
                ok, user_id = login_user(username, password)
                if ok:
                    st.success("Login Successful!")
                    st.session_state["logged_in"] = True
                    st.session_state["user_id"] = user_id
                    st.experimental_rerun()
                else:
                    st.error("Invalid credentials")

        with tab2:
            r_user = st.text_input("New Username", key="r_user")
            r_pass = st.text_input("New Password", type="password", key="r_pass")
            if st.button("Register", key="register_btn"):
                ok, msg = register_user(r_user, r_pass)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    if not DB_STATUS:
        st.info("⚠️ Database not connected. Running in Offline Mode (Data will be lost on restart).")

# ------------------------------------------------------
# MAIN APP AFTER LOGIN
# ------------------------------------------------------
def app_main():
    with st.sidebar:
        st.markdown("<div style='text-align: center; padding: 1rem;'>", unsafe_allow_html=True)
        st.image("https://cdn-icons-png.flaticon.com/512/2395/2395798.png", width=120)
        st.markdown("<h2 style='color: #2563eb; margin-bottom: 0;'>CattleLens</h2>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: #64748b; font-size: 0.9rem;'>User: {st.session_state.get('user_id')}</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Custom Navigation
        page = st.radio(
            "Navigation", 
            ["Breed Identifier", "Breed Encyclopedia", "My Analysis"], 
            index=0,
            format_func=lambda x: f" {x}"
        )
        
        st.markdown("---")
        if st.button("Logout"):
            st.session_state.clear()
            st.rerun()

    # ------------------------------ IDENTIFIER -------------------------
    if page == "Breed Identifier":
        st.markdown("<h2 style='text-align: center;'>📸 AI Breed Scanner</h2>", unsafe_allow_html=True)
        col1, col2 = st.columns([1, 1])
        with col1:
            st.info("Upload an image of a cow or buffalo to identify its breed.")
            upload = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], key="upload_img")
        with col2:
            if upload:
                try:
                    image = Image.open(upload).convert("RGB")
                    st.image(image, caption="Uploaded Image", use_column_width=True)
                except Exception as e:
                    st.error(f"Cannot open image: {e}")
                    image = None

                if image and st.button("🔍 Analyze Breed", key="analyze_btn"):
                    with st.spinner("Processing image with AI..."):
                        # small UX delay
                        _time.sleep(0.8)
                        
                        # 1. Check for Human
                        if is_human(image):
                            st.error("⚠️ Invalid Image: Human detected. Please upload a clear image of a cattle breed.")
                            breed = None
                        else:
                            breed, confidence = ai_predict_breed(image)
                    
                    if breed:
                        st.success("Analysis Complete!")

                        # ENHANCED RESULT CARD (includes lifespan, milk yield, origin, type, special features)
                        if breed in breed_info:
                            info = breed_info[breed]

                            st.markdown(
                                textwrap.dedent(f"""
                                <div class="glass-card" style="border-left: 6px solid #2563eb; background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(255,255,255,0.6) 100%);">
                                    <div style="display:flex; align-items:center; justify-content: space-between; margin-bottom: 20px;">
                                        <div>
                                            <h2 style="margin:0; color:#1e3a8a; font-family: 'Outfit', sans-serif; font-size: 2rem;">🐄 {breed}</h2>
                                            <div style="display:flex; align-items:center; gap: 10px; margin-top: 5px;">
                                                <span style="background: #dbeafe; color: #1e40af; padding: 4px 12px; border-radius: 20px; font-size: 0.85rem; font-weight: 600;">Confidence: {confidence:.1f}%</span>
                                                <span style="background: #fef3c7; color: #92400e; padding: 4px 12px; border-radius: 20px; font-size: 0.85rem; font-weight: 600;">{info['type']}</span>
                                            </div>
                                        </div>
                                    </div>

                                    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap:15px; margin-bottom: 20px;">
                                        <div style="background: rgba(255,255,255,0.6); padding: 15px; border-radius: 16px; text-align: center; border: 1px solid rgba(255,255,255,0.5);">
                                            <div style="font-size: 1.5rem; margin-bottom: 5px;">🥛</div>
                                            <div style="font-size: 0.75rem; color: #64748b; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">Milk Yield</div>
                                            <div style="font-weight: 600; color: #0f172a; font-size: 0.95rem;">{info['milk_yield']}</div>
                                        </div>
                                        <div style="background: rgba(255,255,255,0.6); padding: 15px; border-radius: 16px; text-align: center; border: 1px solid rgba(255,255,255,0.5);">
                                            <div style="font-size: 1.5rem; margin-bottom: 5px;">⏳</div>
                                            <div style="font-size: 0.75rem; color: #64748b; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">Lifespan</div>
                                            <div style="font-weight: 600; color: #0f172a; font-size: 0.95rem;">{info['lifespan']}</div>
                                        </div>
                                        <div style="background: rgba(255,255,255,0.6); padding: 15px; border-radius: 16px; text-align: center; border: 1px solid rgba(255,255,255,0.5);">
                                            <div style="font-size: 1.5rem; margin-bottom: 5px;">🌍</div>
                                            <div style="font-size: 0.75rem; color: #64748b; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">Origin</div>
                                            <div style="font-weight: 600; color: #0f172a; font-size: 0.95rem;">{info['region']}</div>
                                        </div>
                                    </div>

                                    <div style="background: rgba(248, 250, 252, 0.7); padding: 20px; border-radius: 16px; border: 1px solid rgba(226, 232, 240, 0.6);">
                                        <h4 style="color:#334155; margin: 0 0 10px 0; font-weight: 700; font-size: 1rem; display:flex; align-items:center; gap:8px;">
                                            <span>✨</span> Character & Features
                                        </h4>
                                        <p style="margin:0; color: #475569; line-height: 1.6; font-size: 0.95rem;">
                                            {info['special_features']}
                                        </p>
                                    </div>
                                </div>
                                """),
                                unsafe_allow_html=True,
                            )
                        else:
                            # fallback simple card
                            st.markdown(
                                textwrap.dedent(f"""
                                <div class="glass-card" style="border-left: 6px solid #f59e0b;">
                                    <h3 style="margin:0;color:#b45309;">{breed}</h3>
                                    <p style="margin:4px 0 0 0;"><b>AI Confidence:</b> {confidence:.1f}%</p>
                                    <p style="margin-top:8px;">No additional breed info available.</p>
                                </div>
                                """),
                                unsafe_allow_html=True,
                            )

                    # Save to DB / In-memory
                    record = {
                        "user_id": st.session_state.get("user_id"),
                        "breed": breed,
                        "confidence": float(confidence),
                        "filename": getattr(upload, "name", "uploaded_image"),
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    try:
                        predictions_col.insert_one(record)
                    except Exception as e:
                        st.warning(f"Warning: could not save prediction to DB: {e}")
                        # if in-memory, insert_one should work; if pymongo fails, we warn

    # ------------------------------ BREED INFO ------------------------
    elif page == " Breed Encyclopedia":
        st.markdown("<h2 class='main-header' style='font-size: 2.5rem;'>📚 Breed Encyclopedia</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align:center; color:#64748b; margin-bottom: 30px;'>Comprehensive guide to Indian Cattle & Buffalo Breeds</p>", unsafe_allow_html=True)
        
        # Search filter
        search_term = st.text_input("🔍 Search Breeds", placeholder="Type breed name...").strip().lower()
        
        filtered_breeds = [b for b in breed_info.keys() if search_term in b.lower()] if search_term else list(breed_info.keys())
        
        if not filtered_breeds:
            st.warning("No breeds found matching your search.")
        
        # Grid Layout
        cols = st.columns(3)
        for i, breed in enumerate(filtered_breeds):
            info = breed_info[breed]
            with cols[i % 3]:
                st.markdown(
                    f"""
                    <div class="glass-card" style="padding: 1.5rem; height: 100%; transition: transform 0.2s;">
                        <h3 style="color: #2563eb; margin-bottom: 0.5rem;">{breed}</h3>
                        <div style="margin-bottom: 10px;">
                            <span style="background: #e0f2fe; color: #0369a1; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: 600;">{info['type']}</span>
                            <span style="background: #f1f5f9; color: #475569; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; margin-left: 5px;">{info['region']}</span>
                        </div>
                        <p style="font-size: 0.9rem; color: #475569; margin-bottom: 5px;"><b>Milk:</b> {info['milk_yield']}</p>
                        <p style="font-size: 0.9rem; color: #475569; margin-bottom: 5px;"><b>Lifespan:</b> {info['lifespan']}</p>
                        <p style="font-size: 0.85rem; color: #64748b; margin-top: 10px; line-height: 1.4;">{info['special_features']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------ ANALYSIS --------------------------
    elif page == " My Analysis":
        st.markdown("<h2 class='main-header' style='font-size: 2.5rem;'>📈 Prediction History</h2>", unsafe_allow_html=True)

        try:
            if DB_STATUS:
                query = {"user_id": st.session_state.get("user_id")}
                data = list(predictions_col.find(query))
            else:
                data = predictions_col.find({"user_id": st.session_state.get("user_id")})
        except Exception as e:
            st.error(f"Error retrieving history: {e}")
            data = []

        if not data:
            st.info("No predictions yet. Go to the Identifier tab to start!")
            return

        df = pd.DataFrame(data)
        if "_id" in df.columns:
            # convert object ids to string for nicer display
            df["_id"] = df["_id"].astype(str)
            # df = df.drop(columns=[])  # keep _id for reference

        if not df.empty:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.subheader("📊 Statistics")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Scans", len(df))
            with col2:
                most_common = df["breed"].mode().iloc[0] if not df["breed"].mode().empty else "N/A"
                st.metric("Most Frequent Breed", most_common)
            with col3:
                avg_conf = df["confidence"].mean() if "confidence" in df.columns else 0
                st.metric("Avg. Confidence", f"{avg_conf:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("### Recent Scans")
            st.dataframe(
                df[["breed", "confidence", "time", "filename"]].sort_values(by="time", ascending=False),
                use_container_width=True,
                hide_index=True
            )

# ------------------------------------------------------
# START
# ------------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    login_page()
else:
    app_main()
