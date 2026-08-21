"""
DAY 8 PROJECT — Image Defect Classification Engine
Goal: Raw images lo -> Albumentations se real-time augmentation karo ->
      Pre-trained ResNet ka classification head fine-tune karo (transfer
      learning) -> ONNX format mein export karo -> ONNX Runtime se
      inference chalao aur latency compare karo (PyTorch vs ONNX).

NOTE: Is sandbox environment mein internet access limited hai, isliye:
  1) Hum SYNTHETIC "defect vs normal" images generate kar rahe hain
     (real factory images ke bajaye) -- taake poori pipeline demonstrate
     ho sake bina external dataset download kiye.
  2) ResNet18 ke IMAGENET pretrained weights download NAHI ho paate yahan
     (network restriction) -- code automatically random-init weights pe
     fallback karta hai agar download fail ho. Aapke computer pe (internet
     ke sath) ye khud-ba-khud REAL pretrained weights use karega.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import onnx
import onnxruntime as ort

torch.manual_seed(42)
np.random.seed(42)

os.makedirs("raw_images/defect", exist_ok=True)
os.makedirs("raw_images/normal", exist_ok=True)


# ============================================================
# STEP 1: Synthetic "Defect vs Normal" Raw Images Generate Karo
# ============================================================
def generate_normal_image(size=128):
    """Clean surface -- halka noise wala uniform texture."""
    base_color = np.random.randint(100, 180)
    img = np.full((size, size, 3), base_color, dtype=np.uint8)
    noise = np.random.normal(0, 8, (size, size, 3))
    img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    return img

def generate_defect_image(size=128):
    """Defective surface -- scratch (line) ya spot (circle) ke saath."""
    img = generate_normal_image(size)
    defect_type = np.random.choice(['scratch', 'spot'])
    if defect_type == 'scratch':
        pt1 = (np.random.randint(0, size), np.random.randint(0, size))
        pt2 = (np.random.randint(0, size), np.random.randint(0, size))
        cv2.line(img, pt1, pt2, (30, 30, 30), thickness=np.random.randint(2, 5))
    else:
        center = (np.random.randint(20, size-20), np.random.randint(20, size-20))
        radius = np.random.randint(5, 15)
        cv2.circle(img, center, radius, (20, 20, 20), thickness=-1)
    return img

print("===== Synthetic defect/normal dataset generate ho raha hai... =====")
n_per_class = 300
images, labels = [], []

for i in range(n_per_class):
    images.append(generate_normal_image())
    labels.append(0)
    images.append(generate_defect_image())
    labels.append(1)

images = np.array(images)
labels = np.array(labels)

for i in range(5):
    cv2.imwrite(f"raw_images/normal/sample_{i}.png", images[labels == 0][i])
    cv2.imwrite(f"raw_images/defect/sample_{i}.png", images[labels == 1][i])

print(f"Total images: {len(images)} ({n_per_class} normal, {n_per_class} defect)")
print("Sample raw images saved to raw_images/normal/ and raw_images/defect/")

indices = np.random.permutation(len(images))
split = int(0.8 * len(images))
train_idx, test_idx = indices[:split], indices[split:]
X_train_raw, y_train = images[train_idx], labels[train_idx]
X_test_raw, y_test = images[test_idx], labels[test_idx]
print(f"Train: {len(X_train_raw)}, Test: {len(X_test_raw)}")


# ============================================================
# STEP 2: Albumentations -- Real-Time Data Augmentation
# ============================================================
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=25, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.GaussNoise(std_range=(0.02, 0.08), p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

test_transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

print("\n===== Albumentations Augmentation Pipeline =====")
print("Train transforms: HorizontalFlip, Rotate(+/-25deg), BrightnessContrast, GaussianNoise, Normalize")

sample_img = X_train_raw[0]
augmented = train_transform(image=sample_img)['image']
print(f"Original image shape: {sample_img.shape} -> Augmented tensor shape: {augmented.shape}")


# ============================================================
# STEP 3: PyTorch Dataset class
# ============================================================
class DefectDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        augmented = self.transform(image=img)['image']
        return augmented, torch.tensor(label, dtype=torch.long)


train_dataset = DefectDataset(X_train_raw, y_train, train_transform)
test_dataset = DefectDataset(X_test_raw, y_test, test_transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)


# ============================================================
# STEP 4: Transfer Learning -- Pre-trained ResNet fine-tune karo
# ============================================================
print("\n===== Pre-trained ResNet18 load ho raha hai... =====")
try:
    resnet = models.resnet18(weights='IMAGENET1K_V1')
    print("SUCCESS: Real ImageNet pretrained weights loaded.")
except Exception as e:
    print(f"NOTE: Pretrained weights download failed in this sandbox ({type(e).__name__}).")
    print("Falling back to random-initialized ResNet18 architecture.")
    print("On your machine (with internet), this will automatically use REAL pretrained weights.")
    resnet = models.resnet18(weights=None)

for param in resnet.parameters():
    param.requires_grad = False

num_features = resnet.fc.in_features
resnet.fc = nn.Linear(num_features, 2)

print(f"Classification head replaced: {num_features} features -> 2 classes (normal/defect)")
print(f"Trainable parameters: {sum(p.numel() for p in resnet.parameters() if p.requires_grad):,}")
print(f"Frozen parameters: {sum(p.numel() for p in resnet.parameters() if not p.requires_grad):,}")


# ============================================================
# STEP 5: Fine-Tuning Training Loop
# ============================================================
device = torch.device("cpu")
resnet = resnet.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(resnet.fc.parameters(), lr=0.001)

print("\n===== Fine-Tuning shuru ho raha hai (sirf classification head) =====")
EPOCHS = 5
resnet.train()
for epoch in range(EPOCHS):
    epoch_loss, correct, total = 0, 0, 0
    for imgs, lbls in train_loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        outputs = resnet(imgs)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        correct += (outputs.argmax(1) == lbls).sum().item()
        total += lbls.size(0)

    print(f"Epoch {epoch+1}/{EPOCHS} -- Loss: {epoch_loss/len(train_loader):.4f} -- Train Acc: {100*correct/total:.2f}%")


# ============================================================
# STEP 6: Test Set Evaluation
# ============================================================
resnet.eval()
correct, total = 0, 0
with torch.no_grad():
    for imgs, lbls in test_loader:
        outputs = resnet(imgs)
        correct += (outputs.argmax(1) == lbls).sum().item()
        total += lbls.size(0)

test_accuracy = 100 * correct / total
print(f"\n===== Test Accuracy: {test_accuracy:.2f}% =====")


# ============================================================
# STEP 7: Model ko ONNX Format mein Export Karo
# ============================================================
print("\n===== ONNX Export ho raha hai... =====")
dummy_input = torch.randn(1, 3, 128, 128)
onnx_path = "defect_classifier.onnx"

resnet.eval()
torch.onnx.export(
    resnet, dummy_input, onnx_path,
    input_names=['input'], output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
    opset_version=18
)

onnx_model = onnx.load(onnx_path)
onnx.checker.check_model(onnx_model)
print(f"ONNX model exported and verified: {onnx_path}")
print(f"File size: {os.path.getsize(onnx_path) / (1024*1024):.2f} MB")


# ============================================================
# STEP 8: Latency Comparison -- PyTorch vs ONNX Runtime
# ============================================================
print("\n===== Latency Benchmark: PyTorch vs ONNX Runtime =====")

n_trials = 100
test_input = torch.randn(1, 3, 128, 128)

resnet.eval()
with torch.no_grad():
    for _ in range(5):
        _ = resnet(test_input)
    start = time.perf_counter()
    for _ in range(n_trials):
        _ = resnet(test_input)
    pytorch_time = (time.perf_counter() - start) / n_trials * 1000

ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
onnx_input = {'input': test_input.numpy()}
for _ in range(5):
    _ = ort_session.run(None, onnx_input)
start = time.perf_counter()
for _ in range(n_trials):
    _ = ort_session.run(None, onnx_input)
onnx_time = (time.perf_counter() - start) / n_trials * 1000

print(f"PyTorch avg inference time:      {pytorch_time:.3f} ms")
print(f"ONNX Runtime avg inference time: {onnx_time:.3f} ms")
speedup = pytorch_time / onnx_time
print(f"Speedup: {speedup:.2f}x {'faster' if speedup > 1 else 'slower'} with ONNX Runtime")


# ============================================================
# STEP 9: Verify ONNX predictions match PyTorch predictions
# ============================================================
resnet.eval()
with torch.no_grad():
    pytorch_output = resnet(test_input).numpy()
onnx_output = ort_session.run(None, {'input': test_input.numpy()})[0]

max_diff = np.abs(pytorch_output - onnx_output).max()
print(f"\n===== Correctness Check =====")
print(f"Max difference between PyTorch and ONNX outputs: {max_diff:.8f}")
print(f"Outputs match (tolerance 1e-4)? {max_diff < 1e-4}")
