# Industrial Anomaly Detection

This repository contains an implementation for an **industrial anomaly detection and segmentation** challenge. The objective is to identify and localize manufacturing defects by predicting a pixel-wise anomaly score map from images belonging to multiple industrial object categories.

Our approach combines several complementary methods, leveraging both **supervised** and **unsupervised** anomaly detection techniques:

* **DINOv2-based patch classifiers**

  * Supervised Logistic Regression baseline
  * MLP classifier with hard-negative mining ("Esagerato")
  * Teacher–Student extension with an autoencoder reconstruction branch
* **CNN segmentation models**

  * ConvNeXt-L + FPN decoder
  * ResNet-50 + FPN decoder
  * ResNet-UNet trained on synthetically generated anomalies
* **PatchCore** unsupervised memory-bank baseline
* **Two-stage ensemble strategy**

  * Per-class weighted ensemble
  * Final ensemble combining the best DINO-based models with the segmentation/PatchCore branch

The final ensemble achieved a **0.9382 Pixel-Level Average Precision** on the private leaderboard, ranking 1st in the challenge with a margin of over 1.5 percentage points over the second place submission.

## Repository Structure

```
.
├── src/          # Source code for all models, training and inference pipelines
├── Report.pdf    # Short project report summarizing the proposed approach
├── Slides.pdf    # Presentation with detailed methodology, implementation choices,
│                 # and experimental results
└── README.md
```

The project codes and implementation is contained inside the **`src/`** directory.

For a high-level overview of the approach, refer to **`Report.pdf`**. For a more detailed explanation of the implementation, model architectures, training pipeline, and qualitative results, the **`Slides.pdf`** provide a more comprehensive description with **figures and visualizations**.
