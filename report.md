# Facial Emotion Recognition on FER2013

**Team:** [Name 1], [Name 2], [Name 3]
**Course:** [Course name and code]
**Date:** [Date]

## 1. Introduction
This project builds a system that classifies the emotion shown in a face image into one of seven classes. We compare a small CNN trained from scratch with a ResNet18 model that is pretrained on ImageNet and fine-tuned on our data. [Add motivation and application areas here.]

## 2. Dataset
We use FER2013 (Kaggle: `msambare/fer2013`), a collection of 48x48 grayscale face images labelled with seven emotions.

| Emotion | Train images |
|---|---|
| angry | 3,995 |
| disgust | 436 |
| fear | 4,097 |
| happy | 7,215 |
| neutral | 4,965 |
| sad | 4,830 |
| surprise | 3,171 |

The official training folder (28,709 images) is split 85% for training (24,402) and 15% for validation (4,307), using a fixed random seed of 42. The official test folder (7,178 images) is used only for the final evaluation. The classes are imbalanced: `happy` has about 16 times as many images as `disgust`.

## 3. Methodology
**Preprocessing.** Images are converted to grayscale. For the baseline, pixel values are normalized to [-1, 1]. For ResNet18, images are copied to three channels, resized to 96x96, and normalized with ImageNet statistics. Training images also get random horizontal flips and random rotations of up to 10 degrees.

**Baseline CNN.** Three convolution blocks (32, 64, 128 filters, each followed by max pooling), then a fully connected layer of 256 units with dropout 0.5 and a 7-way output. Trained with cross-entropy loss and the Adam optimizer (learning rate 0.001) for 15 epochs. The checkpoint with the best validation accuracy is kept.

**ResNet18 (transfer learning).** The ImageNet-pretrained ResNet18 is loaded and its final layer is replaced by a 7-way linear layer. Trained with Adam (learning rate 0.0003) for 8 epochs on the same split, keeping the best validation checkpoint.

## 4. Results
Both models are evaluated on the official test set of 7,178 images.

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Baseline CNN | 0.57 | [fill in from report] |
| ResNet18 | 0.65 | [fill in from report] |

Per-class F1 scores for ResNet18: happy 0.85, surprise 0.77, neutral 0.63, disgust 0.57, angry 0.54, sad 0.50, fear 0.48.

[Insert confusion matrices: `confusion_matrix_baseline.png` and `confusion_matrix_resnet.png`.]

The baseline CNN reaches about 0.70 training accuracy by epoch 9 while validation accuracy stays near 0.57, so it begins to overfit. ResNet18 reaches 0.76 training accuracy by epoch 8, and its validation accuracy peaks at 0.641 in epoch 6.

## 5. Discussion
- ResNet18 improves accuracy by 8 points over the baseline, mainly on the minority classes `disgust` and `fear`.
- `happy` and `surprise` are the easiest classes. `fear` and `sad` are often confused with each other and with `neutral`.
- [Add your own observations from the confusion matrices.]
- [Explain why pretrained features help with a small dataset.]

## 6. Limitations and Responsible AI
- **Low resolution.** Images are 48x48 pixels, so fine facial detail is lost.
- **Label noise.** FER2013 labels were collected from crowd annotations and are known to be noisy. Some images are ambiguous even for humans.
- **Class imbalance.** `disgust` has only 436 training images, which lowers its recall.
- **Limited demographic information.** The dataset does not record age, gender, or ethnicity, so we cannot measure bias across groups. Performance may differ between populations.
- **Possible identity overlap.** The dataset does not identify people, so we cannot confirm that the same person does not appear in both training and test images.
- **Emotion is not directly observable.** A facial expression does not always match what a person feels. Culture and context also change how emotions are shown.
- **Privacy.** Face images are personal data. Storing or processing them needs consent and a clear purpose.
- **Misuse risk.** Emotion recognition is used in hiring, surveillance, and monitoring. Those uses can be harmful and unfair. We do not endorse them, and the model should not make decisions about people.

## 7. Conclusion
[Summarize: two models, best result, main lesson, and the most important next step.]

## 8. References
1. FER2013 dataset, Kaggle: https://www.kaggle.com/datasets/msambare/fer2013
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.
3. Goodfellow, I. J., et al. (2013). Challenges in representation learning: A report on three machine learning contests. (FER2013 origin)
4. PyTorch and torchvision documentation.
