# Facial Emotion Recognition on FER2013
 
Classifies a 48x48 grayscale face image into one of 7 emotions:
angry, disgust, fear, happy, neutral, sad, surprise.
 
Two models are compared:
1. **Baseline CNN** (3 conv blocks trained from scratch): 57% test accuracy
2. **ResNet18** (ImageNet pretrained, fine-tuned): 65% test accuracy
 
## Dataset
- **Source:** FER2013, Kaggle dataset `msambare/fer2013` (https://www.kaggle.com/datasets/msambare/fer2013)
- **Size:** 28,709 training images, 7,178 test images
- **Split:** the training folder is split 85% train / 15% validation (seed 42). The official test folder is used only for final evaluation.
 
## Setup
```bash
pip install -r requirements.txt
```
A GPU is recommended for training. The demo runs on CPU.
 
## Run the notebook
Open `notebooks/emotion_recognition.ipynb` in Colab or Jupyter and run the cells in order. The dataset downloads automatically through `kagglehub`.
 
## Run the demo
Put a trained checkpoint (`resnet18_emotion.pth`) in the project root, then:
```bash
python demo.py path/to/face.jpg
```
It prints the predicted emotion and the probability for each class.
 
## Repository layout
```
├── README.md
├── requirements.txt
├── demo.py                  # CLI demo: image -> emotion
├── notebooks/
│   └── emotion_recognition.ipynb
├── report/
│   └── report.md            # source for the 6-10 page PDF report
└── slides/                  # viva slides (max 8)
```
 
## Team
| Member | Role | GitHub |
|---|---|---|
| Areesha | Model developer (CNN and ResNet18 training) | @your-username |
| Alishba | Data and evaluation (split, metrics, confusion matrices) | @your-username |
| Rehan | Documentation and presentation (report, slides) | @your-username |
| Ershad | Demo and testing (demo.py, README) | @your-username |
 
Every member must have commits in this repository.
 
## Limitations and responsible AI
See the "Limitations and Responsible AI" section of the report. In short: the images are low resolution, the classes are imbalanced, the labels are noisy, and emotion is not reliably readable from a face alone. The model should not be used for hiring, surveillance, or any decision about a person.
 
