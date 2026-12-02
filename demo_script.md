# Demo script (video was not recorded)

This is a narration for a 3 to 5 minute walkthrough. No video file, Drive link, or YouTube link was created.

1. Open the project folder and say that the work is an AI-assisted reference for Track C, Fashion-MNIST, and is not a claim that a plagiarism rule is satisfied. (20 seconds)
2. Show the class grid in `outputs/figures/sample_images.png` and the balanced counts in `class_distribution.png`. State the split: 42,000 / 9,000 / 9,000 from the official training set, plus the untouched official 10,000. (30 seconds)
3. Show `architecture_diagram.png` and explain the 28-14-7-4 encoder and the 2,048-unit decoder projection. (30 seconds)
4. Show `ae_loss_curves.png` and one reconstruction grid. Read the holdout MSE values from `outputs/metrics.json`, not from memory. (40 seconds)
5. Show `classification_comparison.png`. Point at the baseline CNN and the best holdout-F1 model named in the metrics file. (30 seconds)
6. Show `confusion_best.png`, `misclassified.png`, and `gradcam.png`. Say that shirt, coat, pullover, and T-shirt/top are the pairs to inspect. (40 seconds)
7. Show `latent_tsne.png` and `anomaly_roc.png`. Say the anomaly ROC is synthetic Gaussian noise, not a new dataset. Read the AUC from metrics.json. (30 seconds)
8. Show `semi_supervised.png` and state the 4,200-label comparison. (20 seconds)
9. Close with what was not built: no web API, no Docker deployment, no recorded video, no adversarial autoencoder. (20 seconds)

To repeat a single prediction after the weights exist:

```text
python predict.py --index 0
```
