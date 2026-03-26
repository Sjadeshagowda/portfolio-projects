import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

MODEL_PATH = 'cattle_model.pth'
CLASS_NAMES_PATH = 'class_names.txt'

if not os.path.exists(MODEL_PATH):
    print('Model file not found')
    exit(1)

with open(CLASS_NAMES_PATH, 'r') as f:
    class_names = [line.strip() for line in f.readlines()]

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

image_path = r'C:/Users/SHARATH BHOOPAL/.gemini/antigravity/brain/1a6ecd09-5b07-4613-93bd-9557da849607/uploaded_image_1763993645817.png'
img = Image.open(image_path).convert('RGB')
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
input_tensor = preprocess(img).unsqueeze(0)
with torch.no_grad():
    output = model(input_tensor)
    probs = torch.nn.functional.softmax(output[0], dim=0)
    conf, idx = torch.max(probs, 0)
    breed = class_names[idx.item()]
    print(f'Breed: {breed}, Confidence: {conf.item()*100:.2f}%')
