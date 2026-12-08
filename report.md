# Facial Emotion Recognition on FER2013
 
**Team:** Areesha, Alishba, Rehan, Ershad
**Course:** AI
**Date:** 8 December 2026
 
---
 
## 1. Introduction
 
Facial expressions are one of the main ways people communicate emotion. Automatic emotion recognition from faces is used in education, accessibility tools, human-computer interaction, and market research. It is also a difficult computer vision task: expressions are subtle, people express the same emotion differently, and many labels are ambiguous.
 
This project builds a classifier that predicts one of seven emotions (angry, disgust, fear, happy, neutral, sad, surprise) from a 48x48 grayscale face image. We compare two approaches:
 
1. A small convolutional neural network (CNN) trained from scratch.
2. A ResNet18 model pretrained on ImageNet and fine-tuned on our data (transfer learning).
 
Our goals are to build both models with the same data split and metrics, to compare them fairly on a held-out test set, and to be honest about the limitations of the dataset and the task.
 
## 2. Dataset
 
We use **FER2013**, published on Kaggle as `msambare/fer2013` (https://www.kaggle.com/datasets/msambare/fer2013). It contains grayscale face images of size 48x48 pixels, labelled with seven emotions. The dataset is provided in an official `train` and `test` split.
 
The number of training images per class is shown below.
 
| Emotion | Train images |
|---|---|
| angry | 3,995 |
| disgust | 436 |
| fear | 4,097 |
| happy | 7,215 |
| neutral | 4,965 |
| sad | 4,830 |
| surprise | 3,171 |
| **Total** | **28,709** |
 
The classes are imbalanced. `happy` has about 16 times as many images as `disgust`. This affects the results, especially for the minority classes.
 
**Data split.** We split the official training folder into 85% for training and 15% for validation, using a fixed random seed (42) so the split is reproducible:
 
| Split | Images | Used for |
|---|---|---|
| Train | 24,402 | Learning model weights |
| Validation | 4,307 | Choosing the best epoch |
| Test | 7,178 | Final evaluation only (official test folder) |
 
The test set was not used for training or for choosing the model. The checkpoint with the best validation accuracy was selected, and only then was the test set evaluated.
 
## 3. Methodology
 
### 3.1 Preprocessing
 
- **Baseline CNN:** images are converted to grayscale and normalized to the range [-1, 1] with mean 0.5 and standard deviation 0.5.
- **ResNet18:** images are converted to three channels (the grayscale value is copied to RGB), resized to 96x96, and normalized with the ImageNet mean and standard deviation. Training images also use random horizontal flips and random rotations of up to 10 degrees. These augmentations make the training data more varied. Validation and test images are not augmented.
 
### 3.2 Baseline CNN
 
The baseline has three convolution blocks with 32, 64, and 128 filters. Each block uses a 3x3 convolution, a ReLU activation, and 2x2 max pooling. The features are flattened and passed to a fully connected layer with 256 units, ReLU, dropout (0.5), and a final layer with 7 outputs.
 
- Loss: cross-entropy
- Optimizer: Adam, learning rate 0.001
- Batch size: 64
- Epochs: 15, keeping the checkpoint with the best validation accuracy
 
### 3.3 ResNet18 (transfer learning)
 
We load ResNet18 with ImageNet weights and replace its final layer with a linear layer that has 7 outputs. All layers are fine-tuned.
 
- Loss: cross-entropy
- Optimizer: Adam, learning rate 0.0003 (lower, because the backbone is already trained)
- Batch size: 64
- Epochs: 8, keeping the checkpoint with the best validation accuracy
 
### 3.4 Evaluation
 
We report overall accuracy, per-class precision, recall, and F1 score, and a confusion matrix, all computed on the test set. Accuracy alone can hide poor results on minority classes, so per-class metrics are also important.
 
## 4. Results
 
### 4.1 Overall performance
 
| Model | Test accuracy | Macro F1 |
|---|---|---|
| Baseline CNN | 0.57 | 0.52 |
| ResNet18 (fine-tuned) | 0.65 | 0.62 |
 
Macro F1 is the unweighted average of the seven per-class F1 scores. We use it because it gives each emotion the same importance, regardless of how many images it has.
 
### 4.2 Per-class F1 score
 
| Emotion | Baseline CNN | ResNet18 | Change |
|---|---|---|---|
| angry | 0.47 | 0.54 | +0.07 |
| disgust | 0.37 | 0.57 | +0.20 |
| fear | 0.34 | 0.48 | +0.14 |
| happy | 0.78 | 0.85 | +0.07 |
| neutral | 0.52 | 0.63 | +0.11 |
| sad | 0.45 | 0.50 | +0.05 |
| surprise | 0.72 | 0.77 | +0.05 |
 
ResNet18 is better than the baseline on every class. The largest gains are on `disgust` (+0.20) and `fear` (+0.14), the two most difficult classes for the baseline.
 
### 4.3 Confusion matrices
 
The confusion matrices for both models are shown in `figures/confusion_matrix_baseline.png` and `figures/confusion_matrix_resnet.png`.
 
![Baseline CNN confusion matrix](figures/confusion_matrix_baseline.png)
 
![ResNet18 confusion matrix](figures/confusion_matrix_resnet.png)
 
In the baseline CNN matrix, the largest mix-ups are between **sad** and **neutral**: 265 sad images are predicted as neutral, and 257 neutral images are predicted as sad. **Fear** is most often predicted as **sad** (270 images), followed by **neutral** (163). Angry is also often predicted as sad (206 images). Neutral faces may look similar to low-intensity sadness, and fear shares a downturned mouth and raised brows with sad, which may explain these errors.
 
In the ResNet18 matrix, the same pairs are still the most common errors, but the counts are lower. **Sad** is predicted as **neutral** 226 times (down from 265) and as **fear** 203 times, while **neutral** is predicted as **sad** 159 times (down from 257). **Fear** is predicted as **sad** 173 times (down from 270). Correct predictions also increase for most classes: disgust rises from 28 to 59, happy from 1,420 to 1,516, and surprise from 565 to 679. A new pattern appears in ResNet18: **fear** is predicted as **surprise** 116 times, which suggests that wide-open eyes and raised brows are shared features of both emotions.
 
### 4.4 Training behaviour
 
The baseline CNN's training accuracy rises to about 0.70 by epoch 9 while its validation accuracy stays near 0.57, which shows signs of overfitting. ResNet18 reaches a training accuracy of about 0.76 by epoch 8, and its validation accuracy peaks at 0.641 in epoch 6. The best ResNet18 checkpoint is the one used for the test results.
 
## 5. Discussion
 
**Transfer learning helps.** ResNet18 improves test accuracy by 8 percentage points over the CNN trained from scratch (0.65 vs 0.57). A model pretrained on ImageNet already knows useful visual features, such as edges, textures, and shapes. This matters most when the training set is small or uneven, as it is here.
 
**Minority classes benefit most.** The largest improvement is on `disgust`, which has only 436 training images. The F1 score rises from 0.37 to 0.57. This suggests that better features help the model learn from few examples, but `disgust` is still weaker than the large classes.
 
**Some emotions are easier than others.** `happy` (F1 0.85) and `surprise` (F1 0.77) are the easiest to recognize. A smile is a clear visual signal, and surprise often shows as wide-open eyes and mouth. `fear` (F1 0.48), `sad` (F1 0.50), and `angry` (F1 0.54) are the hardest. These expressions are subtle, and they share visual features with each other.
 
In both confusion matrices, most large errors come from neutral, sad, and fear being predicted as one another. These emotions have subtle facial differences, so small changes in the mouth or eyebrows can decide the label. This suggests that the model needs finer detail than 48x48 images provide, and that label ambiguity between these classes is also a cause. The ResNet18 matrix confirms this pattern: the same pairs remain the most common errors, but with fewer mistakes overall, so transfer learning reduces the confusion without removing it.
 
**Why the scores are not higher.** Several factors limit performance:
- The images are only 48x48 pixels, so fine detail around the eyes and mouth is lost.
- FER2013 labels were collected from crowd annotations, so some images are ambiguous or wrongly labelled.
- The classes are imbalanced, so the model sees far fewer examples of `disgust`.
- Human agreement on emotion labels is itself not perfect, so the achievable accuracy is limited.
 
**Possible improvements.** Class-weighted loss or oversampling could help the minority classes. Stronger augmentation, a longer training schedule with early stopping, and testing larger input sizes could also improve results.
 
## 6. Limitations and Responsible AI
 
**Data quality.** The images are low resolution (48x48) and the labels are noisy. Some faces are ambiguous even to human annotators. Errors in the labels set an upper limit on what any model can learn.
 
**Class imbalance.** `disgust` has 436 training images, while `happy` has 7,215. The model learns less about rare classes, and their performance is lower. Accuracy on the full test set can look acceptable even when a minority class performs poorly, which is why we report per-class F1.
 
**Unknown demographics.** FER2013 does not record age, gender, ethnicity, or other demographic information. We therefore cannot measure whether the model performs differently for different groups of people. Expression is also shown differently across cultures and individuals, so a model trained on this data may work less well for some populations. Until fairness is measured, the results should not be assumed to hold for everyone.
 
**Possible identity overlap.** The dataset does not identify the people in the images, so we cannot confirm whether the same person appears in both the training and test sets. This could make the test results look better than they would on completely new people.
 
**Emotion is not directly observable.** A facial expression does not always reflect what a person feels. People may smile when they are not happy, or hide their feelings. A model that predicts "emotion" is really predicting a visual label, and this should be kept in mind when interpreting the results.
 
**Privacy.** Face images are personal data. Collecting, storing, or processing them requires consent and a clear, legitimate purpose. This project uses a public research dataset, and no new images of people were collected.
 
**Misuse.** Emotion recognition is used in hiring decisions, workplace or classroom monitoring, and surveillance. These uses can be unfair, inaccurate, and harmful to the people being monitored. We do not endorse these applications. The model in this project should not be used to make decisions about people, and the demo is intended for research and learning only.
 
## 7. Conclusion
 
This project compared a CNN trained from scratch with a fine-tuned ResNet18 for seven-class facial emotion recognition on FER2013. ResNet18 achieved 65% test accuracy and a macro F1 of 0.62, compared with 57% and 0.52 for the baseline. Transfer learning was the most effective improvement we tried, and the largest gains were on the minority classes.
 
The results are still limited by low image resolution, noisy labels, and class imbalance. The next steps would be class-weighted training, stronger augmentation, and an analysis of performance across demographic groups before any real-world use.
 
Working on this project taught us that a simple transfer learning baseline can outperform a model trained from scratch, and that honest evaluation with a separate test set matters. With more time, we would balance the classes first and check fairness across groups before building the demo.
 
## 8. References
 
1. Goodfellow, I. J., Erhan, D., Carrier, P. L., et al. (2013). Challenges in representation learning: A report on three machine learning contests. *International Conference on Neural Information Processing.* (Origin of FER2013.)
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR).*
3. FER2013 dataset, Kaggle: https://www.kaggle.com/datasets/msambare/fer2013
4. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems.*
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
 
