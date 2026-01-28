import torch
import torchvision
from torchvision.models.detection import ssd300_vgg16
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

# -----------------------------
# CONFIGURATION
# -----------------------------
MODEL_PATH = "ssd_helmet_model.pth"     # Your saved model
IMAGE_PATH = r"C:\Users\Admin\Desktop\minor\frame001.jpg"  # Test image
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# LOAD MODEL
# -----------------------------
print("Loading SSD model...")
model = ssd300_vgg16(pretrained=False)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print("Model loaded successfully!")

# -----------------------------
# PREDICT FUNCTION
# -----------------------------
def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img_tensor = torchvision.transforms.ToTensor()(img).to(DEVICE)

    with torch.no_grad():
        output = model([img_tensor])[0]

    return img, output

# -----------------------------
# VISUALIZE OUTPUT
# -----------------------------
def show_predictions(img, output):
    fig, ax = plt.subplots(1)
    ax.imshow(img)

    boxes = output["boxes"].cpu().numpy()
    labels = output["labels"].cpu().numpy()
    scores = output["scores"].cpu().numpy()

    CLASSES = ["no_helmet", "helmet"]  # class 0 = no_helmet, 1 = helmet

    for box, lbl, score in zip(boxes, labels, scores):
        if score < 0.5:  # confidence threshold
            continue

        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1

        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor='lime', facecolor='none'
        )
        ax.add_patch(rect)

        label_text = f"{CLASSES[lbl]}: {score:.2f}"
        ax.text(x1, y1, label_text, color='yellow', fontsize=10, weight='bold')

    plt.axis("off")
    plt.show()

# -----------------------------
# RUN PREDICTION
# -----------------------------
print(f"Running prediction on: {IMAGE_PATH}")
img, output = predict_image(IMAGE_PATH)

print("\nDetections:")
print(output)

show_predictions(img, output)
