# Pneumonia Detection from Chest X-rays (MobileNetV2 + Grad-CAM)

## Setup
```
pip install -r requirements.txt
```
Download the Kaggle dataset "Chest X-Ray Images (Pneumonia)" (paultimothymooney/chest-xray-pneumonia).

## Run
```
python train.py --data_dir /path/to/chest_xray
python gradcam.py --model outputs/final.keras --images <some test images>
```
Outputs: `outputs/test_metrics.json`, `confusion_matrix.png`, `roc.png`, `training_curves.png`, `gradcam/*.png`.

## Method
- MobileNetV2 (ImageNet weights), two-phase training: head only, then fine-tune top 30 layers.
- Official `val` folder has 16 images, so train+val are re-split 85/15 **by patient** to avoid leakage; official `test` set is untouched.
- Class weights handle ~3:1 imbalance. Metrics: AUC, sensitivity, specificity (not just accuracy).
- Grad-CAM from the last conv layer (`out_relu`).

## Results

Evaluated on the official held-out test set (624 images: 234 normal, 390 pneumonia) at the default 0.5 threshold.

| Metric | Value |
|---|---|
| AUC | 0.974 |
| Accuracy | 86.5% |
| Sensitivity (pneumonia recall) | 99.2% |
| Specificity | 65.4% |
| Precision (pneumonia) | 82.7% |

Confusion matrix (rows = true, columns = predicted):

|  | Pred. Normal | Pred. Pneumonia |
|---|---|---|
| **True Normal** | 153 | 81 |
| **True Pneumonia** | 3 | 387 |

![ROC curve](outputs/outputs/roc.png)
![Confusion matrix](outputs/outputs/confusion_matrix.png)

**Summary.** The model separates normal from pneumonia well (AUC 0.974) and misses very few pneumonia cases (3 false negatives). Most errors are false positives (81), so it behaves like a cautious screening model. This is likely due to class imbalance in the training data (about 3:1 pneumonia to normal) and a distribution shift between the training and test sets. The 0.5 threshold was not tuned; the high AUC suggests specificity could improve with a threshold selected on the validation set.

### Grad-CAM examples

![Grad-CAM example 1](outputs/outputs/gradcam/IM-0046-0001_gradcam.png)
![Grad-CAM example 2](outputs/outputs/gradcam/NORMAL2-IM-0259-0001_gradcam.png)


## Limitations 
- Single-source pediatric dataset; no external validation.
- Grad-CAM shows where the model looked, not causal evidence.
- Research prototype, not a diagnostic tool.