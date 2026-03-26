import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms


def train_model():
    # Configuration
    DATA_DIR = "dataset"
    MODEL_SAVE_PATH = "cattle_model.pth"
    NUM_EPOCHS = 5
    BATCH_SIZE = 8

    if not os.path.isdir(DATA_DIR):
        print(f"Dataset directory '{DATA_DIR}' not found.")
        return

    # Data transforms
    data_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # Load dataset
    try:
        image_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    if len(image_dataset) == 0:
        print("Dataset is empty.")
        return

    class_names = image_dataset.classes
    print(f"Found {len(class_names)} classes: {class_names}")

    dataloader = torch.utils.data.DataLoader(
        image_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    dataset_size = len(image_dataset)

    # Model setup
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = models.resnet18(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    # Training loop
    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print('-' * 10)
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / dataset_size
        epoch_acc = running_corrects.double() / dataset_size
        print(f"Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

    print("Training complete.")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")
    # Save class names
    with open("class_names.txt", "w") as f:
        for name in class_names:
            f.write(name + "\n")
    print("Class names saved to class_names.txt")


if __name__ == "__main__":
    train_model()