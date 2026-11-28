# Traffic Sign Classifier - GTSRB

**Identify Traffic signs in images and videos with a trained classifier.**

This project gives students and developers a way to explore traffic sign recognition: run a notebook on a photo or video to see a predicted sign and confidence score, or train a model on the German Traffic Sign Recognition Benchmark (GTSRB). It includes a trained ResNet50 checkpoint and a training configuration for EfficientNet-B3, so visitors can try inference or study how the models are built and evaluated.

**Get started:** [Train a model](docs/QUICK_START.md) · [Run the image and video notebook](App/Traffic_Sign_Classifier.ipynb) · [Read the trained model report](src/archive/documentation/GTSRB_resnet50_E18_VAL100.00.md)

## What you can do

- **Recognize signs in photos and videos.** The inference notebook supports common image and video formats and shows the predicted class with a confidence score.
- **Train and compare two model designs.** The training notebook supports ResNet50 (25.6M parameters in its base architecture; 23.5M in the trained classifier) and EfficientNet-B3 (about 12M parameters).
- **Focus training on the sign.** Region of interest (ROI) cropping removes surrounding image content; augmentation varies images during training.
- **Handle uneven class sizes.** Weighted sampling and a weighted loss help with the 43-class dataset's imbalance.
- **Follow and inspect results.** Track top-1 and top-5 accuracy, loss, and learning rate, then review confusion matrices, per-class metrics, error analysis, and more than 10 visualizations.
- **Save and reuse a model.** Checkpoints use descriptive names and retain the weights, optimizer state, training history, and configuration. Dropout, weight decay, early stopping, and gradient clipping are available in training.

The trained ResNet50 reached **99.11% test accuracy on GTSRB**; the [training report](src/archive/documentation/GTSRB_resnet50_E18_VAL100.00.md) records the full evaluation. This is a benchmark result, not a validation of road use.

## Tech stack

![Python logo badge](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch logo badge](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter logo badge](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![OpenCV logo badge](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn logo badge](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

| Technology | Role |
| --- | --- |
| Python | Training, inference, and dataset utilities |
| PyTorch and TorchVision | Model architectures, training, and image transforms |
| Jupyter | Training and inference notebooks |
| OpenCV | Video reading and frame processing |
| scikit-learn | Evaluation metrics and analysis |

See [requirements.txt](requirements.txt) for the complete dependency list. The project is [MIT licensed](LICENSE).

## 📊 Dataset

**GTSRB (German Traffic Sign Recognition Benchmark)**

- **Training Samples**: 39,209 images (split into 90% train, 10% validation)
- **Test Samples**: 12,630 images
- **Classes**: 43 different traffic sign types
- **Image Resolution**: Variable (resized to 224×224 for training)
- **Class Imbalance**: 10-40× ratio between most/least populated classes
- **Data Format**: CSV-based with metadata (ClassId, Width, Height, ROI coordinates)

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher and a Jupyter installation
- NVIDIA GPU with CUDA support recommended for training
- 16 GB RAM minimum (32 GB recommended) and 6 GB GPU VRAM minimum for the documented training setup

### Installation

1. **Clone the repository**

```bash
git clone https://github.com/K1taru/Traffic-Sign-Classifier-Model.git
cd Traffic-Sign-Classifier-Model
```

2. **Install dependencies**

```bash
python3 -m pip install -r requirements.txt jupyter kagglehub
```

3. **Download GTSRB dataset**

```bash
python3 utils/kaggle_dataset_installer.py
```

The installer prints the KaggleHub download location. Copy or extract the `Train/` and `Test/` image folders into `dataset/` alongside the CSV files already in this repository. If Kaggle requests authentication, configure credentials as described in [dataset/README.md](dataset/README.md). The training notebook expects those paths under `dataset/`.

### Training

1. **Open the Jupyter notebook**

```bash
jupyter notebook src/traffic_sign_classifier_model.ipynb
```

2. **Configure model architecture** (Cell 6)

```python
MODEL_ARCH = 'resnet50'  # or 'efficientnet_b3'
```

3. **Run all cells** to train the model

4. **Find your newly trained model** in `models/`. The bundled ResNet50 checkpoint, `GTSRB_resnet50_E18_VAL100.00.pth`, is in [`App/model/`](App/model/).

See [`docs/QUICK_START.md`](docs/QUICK_START.md) for detailed training guide.

### Inference on Images/Videos

1. **Open the inference notebook**

```bash
jupyter notebook App/Traffic_Sign_Classifier.ipynb
```

2. **Place images or videos** in `App/input/` folder

3. **Run all cells** to classify traffic signs
   - Supports images: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`, `.webp`
   - Supports videos: `.mp4`, `.avi`, `.mov`, `.mkv`, `.wmv`

4. **View results** with predicted classes and confidence scores

## 🧠 Model Architectures

### ResNet50 ⭐ **TRAINED MODEL AVAILABLE**
- **Parameters**: 23.5M
- **Pretrained**: ImageNet (IMAGENET1K_V1)
- **Classifier**: Dropout(0.4) → Linear(2048 → 43)
- **Achieved Performance**: 100% validation, 99.11% test accuracy
- **Model File**: [`App/model/GTSRB_resnet50_E18_VAL100.00.pth`](App/model/GTSRB_resnet50_E18_VAL100.00.pth)

### EfficientNet-B3
- **Parameters**: 12M (more efficient)
- **Pretrained**: ImageNet (IMAGENET1K_V1)
- **Classifier**: Dropout(0.4) → Linear(1536 → 43)
- **Expected Accuracy**: 96-99%
- **Status**: Training configuration available

## 🎓 Training Configuration

### Hyperparameters
```python
LEARNING_RATE = 0.0001
MAX_EPOCHS = 30
BATCH_SIZE = 48
VALIDATION_SPLIT = 0.10
DROPOUT_RATE = 0.4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 10
```

### Optimization Techniques
1. **Transfer Learning**: ImageNet pretrained weights
2. **ROI Cropping**: Focus on sign content, remove background
3. **Data Augmentation**: Rotation (±15°), affine, color jitter, perspective, random erasing
4. **Class Balancing**: Weighted random sampling + weighted CrossEntropyLoss
5. **Regularization**: Dropout (0.4) + L2 weight decay (1e-4)
6. **Early Stopping**: Stop training after 10 epochs without validation improvement
7. **Gradient Clipping**: Prevent exploding gradients (max_norm=1.0)
8. **Adaptive Learning Rate**: ReduceLROnPlateau scheduler

### Training Time
- **Per Epoch**: 15-25 minutes (with GPU)
- **Total Training**: 2-4 hours (with early stopping)

## 📈 Performance Metrics

### Tracked Metrics (6 total)
- Top-1 Accuracy (Train & Validation)
- Top-5 Accuracy (Train & Validation)
- Loss (Train & Validation)
- Learning Rate per epoch

### Post-Training Evaluation
- Overall test accuracy
- Balanced accuracy (for imbalanced classes)
- Per-class precision, recall, F1-score
- Confusion matrices (absolute & normalized)
- Top-10 most confused class pairs
- Confidence distribution analysis
- Error analysis by class

## 📊 Visualizations

The notebook generates 10+ comprehensive visualizations:

1. **Training Curves** (4 panels): Top-1 acc, loss, top-5 acc, learning rate
2. **Confusion Matrices** (2 panels): Absolute counts & normalized
3. **Performance Analysis** (6 panels):
   - Per-class accuracy bar chart
   - Precision/Recall/F1 comparison
   - Test set class distribution
   - Confidence distribution (correct vs incorrect)
   - Top-10 confused class pairs
   - Accuracy vs support scatter plot

## 💾 Model Checkpoints

Models are saved with descriptive filenames:
```
models/GTSRB_{architecture}_E{epoch}_VAL{accuracy}.pth
```

**Example**:
```
GTSRB_efficientnet_b3_E22_VAL99.12.pth
```

This is an example filename, not a bundled EfficientNet-B3 checkpoint.

- Architecture: EfficientNet-B3
- Best epoch: 22
- Validation accuracy: 99.12%

### Checkpoint Contents
- Model state dict (weights)
- Optimizer state
- Training history (all 6 metrics)
- Best epoch and validation accuracy
- Architecture name and configuration

## 🔧 Usage Examples

### Load Trained Model
```python
import torch
from torchvision import models
import torch.nn as nn

# Load checkpoint
checkpoint = torch.load('App/model/GTSRB_resnet50_E18_VAL100.00.pth', map_location='cpu')

# Recreate model architecture (ResNet50)
model = models.resnet50(weights=None)
in_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(in_features, 43)
)

# Load weights
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Model trained for {checkpoint['epoch']} epochs")
print(f"Validation accuracy: {checkpoint['val_acc']*100:.2f}%")
```

### Make Predictions
```python
from PIL import Image
from torchvision import transforms

# Define preprocessing
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])

# Load and preprocess image
image = Image.open('path/to/traffic_sign.jpg')
input_tensor = preprocess(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)
    predicted_class = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][predicted_class].item()

print(f"Predicted class: {predicted_class}")
print(f"Confidence: {confidence*100:.2f}%")
```

## 📚 Documentation

- **[QUICK_START.md](docs/QUICK_START.md)**: Step-by-step training guide, configuration reference, troubleshooting
- **[IMPLEMENTATION_VERIFICATION.md](docs/IMPLEMENTATION_VERIFICATION.md)**: Complete technical documentation, verification checklist, performance expectations
- **[GTSRB_resnet50_E18_VAL100.00.md](src/archive/documentation/GTSRB_resnet50_E18_VAL100.00.md)**: Complete training results and evaluation report
- **[preprocessing_changes.md](docs/preprocessing_changes.md)**: Data preprocessing documentation

## 🛠️ Requirements

The project uses PyTorch, TorchVision, NumPy, pandas, Matplotlib, seaborn, tqdm, scikit-learn, OpenCV, and Graphviz. Install the version constraints from [`requirements.txt`](requirements.txt); Jupyter and KaggleHub are installed separately in the quick start command above.

Pillow is used for image loading and is installed as a dependency of TorchVision.

## 🐛 Troubleshooting

### CUDA Out of Memory
Reduce `BATCH_SIZE` from 48 to 32 or 16 in the Global Configuration cell.

### Low Accuracy
- Verify ROI cropping is enabled: `USE_ROI_CROP = True`
- Check that weighted sampler is enabled: `USE_WEIGHTED_SAMPLER = True`
- Ensure data augmentation is on: `USE_AUGMENTATION = True`

### Dataset Not Found
Run `python3 utils/kaggle_dataset_installer.py`, then place the downloaded `Train/` and `Test/` folders under `dataset/`. Configure Kaggle credentials if prompted.

See [`docs/QUICK_START.md`](docs/QUICK_START.md) for more troubleshooting tips.

## 🎯 Results

### Achieved Performance
- **ResNet50**: 100% validation accuracy (Epoch 18), 99.11% test accuracy
- **EfficientNet-B3**: 96-99% validation accuracy (expected)

### Key Metrics (ResNet50 - Trained Model)
- **Test Accuracy**: 99.11%
- **Balanced Accuracy**: 98.66% (accounts for class imbalance)
- **Top-5 Accuracy**: 99.97% (correct class in top 5 predictions)
- **Average Confidence**: 99.87% on correct predictions
- **Macro F1-Score**: 98.60%
- **Training Run**: 28 epochs with early stopping
- **Best Epoch**: 18 (100% validation accuracy)

## 🚗 Potential Use Case: Road-Sign Research

Traffic sign recognition is relevant to autonomous-vehicle research. This repository demonstrates classification on GTSRB; the reported results do not establish safety or performance in real driving conditions. Further testing would be needed before any vehicle use.

- **Benchmark Accuracy**: The trained ResNet50 achieved 99.11% test accuracy on GTSRB; EfficientNet-B3's 96–99% range is an expectation, not a measured result here.
- **Balanced Performance**: Weighted training and balanced accuracy help assess less common sign types.
- **Confidence Scores**: Predictions include a confidence score for analysis.
- **Inference Speed**: The model architectures could be optimized for real-time use; this repository does not provide a speed benchmark.
- **Image Variation**: Training augmentation introduces varied conditions, while real-world robustness remains to be evaluated.

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Mixed precision training (FP16) for faster training
- Test-time augmentation (TTA) for higher accuracy
- Model ensemble techniques
- CutMix/MixUp augmentation strategies
- Deployment optimizations (ONNX, TensorRT)

## 📄 License

This project is licensed under the **[MIT License](LICENSE)** - see below for details.

### Why MIT License?
- ✅ **Permissive**: Allows commercial use
- ✅ **Simple**: Short and easy to understand
- ✅ **Popular**: Widely used in machine learning projects
- ✅ **Flexible**: Compatible with proprietary software
- ✅ **Attribution Only**: Only requires credit to original authors

**MIT License Summary**:
- ✅ Commercial use allowed
- ✅ Modification allowed
- ✅ Distribution allowed
- ✅ Private use allowed
- ⚠️ Must include license and copyright notice
- ❌ No warranty provided
- ❌ Authors not liable

The repository's `LICENSE` file contains this text:
```
MIT License

Copyright (c) 2025 K1taru

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

**Alternative License Options**:
- **Apache 2.0**: Similar to MIT but includes explicit patent grant
- **GPL v3**: Copyleft license, derivatives must be open source
- **BSD 3-Clause**: Similar to MIT with additional non-endorsement clause

## 🙏 Acknowledgments

- **Dataset**: [GTSRB Dataset](https://benchmark.ini.rub.de/gtsrb_dataset.html) by Institut für Neuroinformatik
- **Pretrained Models**: ImageNet weights from [PyTorch Model Zoo](https://pytorch.org/vision/stable/models.html)
- **Framework**: [PyTorch](https://pytorch.org/) by Meta AI

## 📧 Contact

- **GitHub**: [@K1taru](https://github.com/K1taru)
- **Project**: [Traffic-Sign-Classifier-Model](https://github.com/K1taru/Traffic-Sign-Classifier-Model)

## 📝 Citation

If you use this project in your research or application, please cite:

```bibtex
@software{gtsrb_classifier_2025,
  author = {K1taru},
  title = {GTSRB Traffic Sign Classifier},
  year = {2025},
  url = {https://github.com/K1taru/Traffic-Sign-Classifier-Model}
}
```

---

**⭐ Star this repository if you find it helpful!**

**🚀 Ready to train your traffic sign classifier? See [docs/QUICK_START.md](docs/QUICK_START.md) to get started!**
