# Feature Extraction Using VGG16

 **VGG16** as a **feature extractor** for image datasets, including the concept, mathematical formulation, and PyTorch implementation.

---

## 1. What Does “Feature Extraction with VGG16” Mean?

**VGG16** is a pretrained Convolutional Neural Network (CNN) trained on the **ImageNet** dataset.  
Instead of using it for end-to-end classification, we **remove the final classifier** and use the network to extract **deep feature vectors** from images.

These extracted features represent:

- **Early layers** → edges and simple patterns  
- **Middle layers** → textures and shapes  
- **Deep layers** → high-level semantic information  

---

## 2. Two Common Ways to Extract Features

### Method 1: Fixed Feature Extractor
- Freeze all VGG16 weights  
- Remove the classification layer  
- Extract feature vectors  
- Train an external classifier (SVM / Random Forest / MLP)

### Method 2: Layer-wise Feature Extraction
- Extract features from:
  - Last convolutional layer  
  - Fully connected (FC) layers  
  - Multiple layers (feature stacking)

---

## 3. VGG16 Architecture (Relevant Parts)
Input Image (224 × 224 × 3)
↓
Convolution Blocks
↓
Feature Map (512 × 7 × 7)
↓
Flatten → 25,088 features
↓
FC layers (4096, 4096, 1000)



**Most commonly used feature vector:**  
`512 × 7 × 7 = 25,088` dimensions

---

## 4. Feature Extraction Formula (Paper-Ready)

Given an input image \( x \):

\[
f_{\text{VGG}}(x) = \phi_{\text{VGG16}}(x)
\]

where:
- \( \phi_{\text{VGG16}} \) is the VGG16 network without the classifier  
- \( f_{\text{VGG}}(x) \in \mathbb{R}^{25088} \)

---

## 5. PyTorch Implementation

### Step 1: Load VGG16 Without Classifier

```python
import torch
import torch.nn as nn
from torchvision import models

# Load pretrained VGG16
vgg16 = models.vgg16(pretrained=True)

# Remove classifier
vgg16.classifier = nn.Identity()

# Freeze all parameters
for param in vgg16.parameters():
    param.requires_grad = False

vgg16.eval()

# Step 2: Image Preprocessing (Important)
from torchvision import transforms
from PIL import Image

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

img = Image.open("sample.png").convert("RGB")
img_tensor = transform(img).unsqueeze(0)  # Shape: [1, 3, 224, 224]

Step 3: Extract Features
with torch.no_grad():
    features = vgg16(img_tensor)

print(features.shape)


Output:

torch.Size([1, 25088])


This vector is the VGG16 feature representation of the image.

6. Using VGG16 Features for Classification
from sklearn.svm import SVC

# X: extracted features, y: labels
classifier = SVC(kernel='linear')
classifier.fit(X_train, y_train)


Common classifiers:

SVM

Random Forest

XGBoost

MLP

7. Extracting Features from a Specific Layer (Advanced)
# Extract convolutional features only
vgg_conv = models.vgg16(pretrained=True).features

with torch.no_grad():
    conv_features = vgg_conv(img_tensor)

print(conv_features.shape)


Output:

[1, 512, 7, 7]


Flatten if required:

conv_features = conv_features.view(1, -1)  # 25,088

8. Feature Extraction for an Entire Dataset
def extract_features(model, dataloader):
    features_list = []
    labels_list = []

    with torch.no_grad():
        for imgs, labels in dataloader:
            feats = model(imgs)
            features_list.append(feats.cpu())
            labels_list.append(labels)

    return torch.cat(features_list), torch.cat(labels_list)

9. Feature Stacking with VGG16 (Optional)
stacked_features = torch.cat(
    (vgg_features, handcrafted_features),
    dim=1
)


This combines deep features with handcrafted features.

10. When to Use VGG16 Feature Extraction?

Small or medium-sized datasets

Limited GPU resources

Need interpretable deep features

Malware image classification (BIG 2015, STPM, CLAHE)
