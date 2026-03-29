import os
from PIL import Image
from torchvision import transforms

folder = "frames"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

for file in os.listdir(folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(folder, file)

        image = Image.open(path).convert("RGB")
        tensor = transform(image)

        print(file)
        print("Tensor shape:", tensor.shape)
        print()