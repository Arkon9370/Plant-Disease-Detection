# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

LeafScope identifies the closest known crop and condition from a leaf photograph. It supports 38 PlantVillage labels across 14 crops. The Flask application displays a model confidence score, an image overlay showing regions that contributed to the prediction, alternative matches, and practical next steps.

## Dataset and preprocessing

The input is the color directory of version 3 of the Kaggle PlantVillage archive. The project matches the archive to the authors’ published train and test manifests. It reserves the published test split for final evaluation and takes approximately 10% of the development leaves for validation, stratified by crop and condition with published leaf groups kept intact. When no published group is available, local copies with the same image identifier stay together. The split uses seed 42. [Kaggle archive](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) · [Published manifests and leaf grouping](https://huggingface.co/datasets/mohanty/PlantVillage)

All 54,305 archive images matched a published path. A byte-level duplicate check removed four training images and one validation image that also appeared in the held-out set. The final partitions contain 39,294 training images, 4,297 validation images, and 10,709 test images.

The supplied `data/PlantVillage` archive contains 41,276 image files across a top-level copy and a nested copy. Matching content and label produced 20,624 distinct labeled images, all already present in the primary dataset. The combined manifest uses the supplied files for 14,909 training records, 1,659 validation records, and 4,065 test records across 15 existing labels. The records retain their existing partition assignments and original sample counts. Both checkpoints were evaluated again using those physical files. [Supplied Kaggle dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)

All images are converted to RGB. Training randomly crops and zooms, rotates by up to 20 degrees, flips, and adjusts brightness, contrast, and saturation. Validation, test, and inference resize deterministically. The models scale pixels to [0, 1] and apply ImageNet channel mean and standard deviation normalization.

## Models

The baseline uses four blocks of 3×3 convolution, batch normalization, ReLU, and max pooling at 96×96 input resolution. Global average pooling and a linear layer produce the 38 class logits. EfficientNet-B0 starts with ImageNet weights at 160×160 input resolution. The classifier trains first with the encoder frozen, then the classifier and later blocks train together at a lower learning rate. Both models use cross-entropy loss, AdamW, and cosine learning-rate schedules. Training selects each checkpoint by validation accuracy. The held-out metrics include per-class precision, recall and F1, as well as macro and support-weighted averages.

The deployed ONNX model returns logits and the selected class’s Grad-CAM map. Both classifiers use global average pooling followed by a linear classifier in evaluation mode, which makes each channel’s spatially averaged logit gradient equal to its classifier weight divided by the feature-map area. The ONNX graph uses that identity to compute Grad-CAM in a single forward pass. The app overlays the positive, normalized heatmap on the uploaded photo. [Grad-CAM paper](https://doi.org/10.1109/ICCV.2017.74)

## Held-out results

Both models exceeded the 90% accuracy target on the same 10,709 images. Training used PyTorch 2.8 and an NVIDIA GeForce RTX 4050 Laptop GPU. The baseline trained for eight epochs with batch size 192. EfficientNet-B0 trained for one frozen-backbone epoch and four fine-tuning epochs with batch size 128. The table reports macro averages, giving each of the 38 labels equal weight.

| Model | Validation accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | 94.07% | 94.68% | 93.36% | 92.66% | 92.60% |
| EfficientNet-B0 | 99.00% | 99.27% | 99.14% | 99.08% | 99.11% |

EfficientNet-B0 identified 10,631 of 10,709 test images correctly, improving accuracy by 4.59 percentage points over the baseline. Its most common errors were tomato yellow leaf curl virus predicted as two-spotted spider mite (eight images) and corn gray leaf spot predicted as northern leaf blight (seven images).

For the 4,065 held-out records loaded from the supplied archive, the baseline reached 91.98% accuracy and 91.23% macro F1. EfficientNet-B0 reached 98.87% accuracy and 98.91% macro F1. These records are part of the 10,709-image test set above. The complete reevaluation reproduced each predicted label from the original run. The evaluation JSON and per-image predictions identify the archive subset.

- Baseline CNN artifacts. [Checkpoint](artifacts/baseline.pt) · [Training history](artifacts/baseline.history.json) · [Metrics](artifacts/evaluation/baseline/metrics.json) · [Per-class report](artifacts/evaluation/baseline/classification_report.csv) · [Confusion matrix](artifacts/evaluation/baseline/confusion_matrix.png)
- EfficientNet-B0 artifacts. [Checkpoint](artifacts/efficientnet_b0.pt) · [Training history](artifacts/efficientnet_b0.history.json) · [Metrics](artifacts/evaluation/efficientnet/metrics.json) · [Per-class report](artifacts/evaluation/efficientnet/classification_report.csv) · [Confusion matrix](artifacts/evaluation/efficientnet/confusion_matrix.png) · [ONNX model](artifacts/classifier.onnx)

## Application testing

The final Docker build ran locally with limits of 512 MiB RAM and 0.1 CPU. Across 36 sequential warm requests using the three bundled samples, median HTTP response time was 291 ms and the 95th percentile was 300 ms. The logged model, preprocessing, and overlay time was 200 ms median and 290 ms at the 95th percentile. Peak container memory during browser and benchmark testing was 186 MiB. A separate stress check with the same model architecture handled two concurrent 16-megapixel uploads under the same limits and returned a validation error for a larger image. [Benchmark data](artifacts/system_metrics.json)

Nine automated API tests passed. Chromium checks covered desktop and mobile widths, sample selection, the file picker, drag-and-drop, invalid-file feedback, the heatmap toggle, alternative matches, and the photo guide. On the three selected held-out photos, ONNX scores and heatmaps agreed with a PyTorch reference that computed gradients through the classifier. The model correctly classified the sample images as healthy apple, corn common rust, and tomato late blight. [Grad-CAM examples](artifacts/gradcam_examples.png)

The [Render Blueprint](render.yaml) specifies the Free Docker plan. The local app and container have been verified. Public deployment requires a connected Render account and Git repository.

## Interpretation and scope

PlantVillage images use controlled capture conditions. Field photos may differ in lighting, background, angle, or symptom progression. The experiment measures closed-set accuracy on PlantVillage. Softmax expresses confidence among the known labels and can be high on an unfamiliar photo. Heatmaps illustrate which features affected the prediction. Suggested actions emphasize monitoring, photo retakes, and confirmation with an extension office before treatment. [Original PlantVillage study](https://doi.org/10.3389/fpls.2016.01419) · [University of Minnesota Extension guidance](https://extension.umn.edu/garden-and-home/yard-and-garden/yard-and-garden-problems/managing-plant-diseases-in-the-home-garden)

## Milestones

| Milestone | Target date |
| --- | --- |
| Acquire the color data, validate the manifests, and build the train, validation, and test sets | December 30, 2026 |
| Train the baseline and transfer models and export the selected checkpoint | December 30, 2026 |
| Evaluate on held-out leaves, generate artifacts, and test the local and containerized application | December 30, 2026 |
| Publish a public demo | After access to the selected hosting account is available |
