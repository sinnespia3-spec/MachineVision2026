
# Machine Vision 2026

**AUT-2802 – Machine Vision**  
UiT – The Arctic University of Norway

## 1. Project Overview

This project investigates the image classification performance of three deep learning models using the Oxford-IIIT Pet dataset.

The experiments focus on weight initialization, weight regularization, early stopping, data augmentation, Cutout, and hyperparameter tuning using Ray Tune.

### Models

- ResNet50
- Swin Tiny Transformer
- Vision Transformer (ViT-B/16)

### Dataset

The Oxford-IIIT Pet dataset contains images of 37 different pet breeds.

The models are evaluated using training, validation, and independent test data.

---

## 2. Repository Structure

| Directory | Description |
|---|---|
| [A_Setup](A_Setup/) | Dataset preparation and initial model setup |
| [B_Baseline](B_Baseline/) | Random and pretrained weight initialization |
| [C1_Data_Augmentation](C1_Data_Augmentation/) | ColorJitter and horizontal flip |
| [C2_Cutout](C2_Cutout/) | Cutout and augmentation combinations |
| [C3_Visualization](C3_Visualization/) | Visualization of augmented images |
| [D_Hyperparameter_Tuning](D_Hyperparameter_Tuning/) | Hyperparameter tuning using Ray Tune |
| [Testing](Testing/) | Independent test evaluation and classification analysis |
| [Report_visualization](Report_visualization/) | Scripts for generating report figures |
| [results](results/) | Experimental results, configurations, and figures |

---

## 3. Experimental Tasks

### Task B – Weight Initialization

Comparison of random and pretrained weight initialization for all three models.

A total of six training experiments were conducted.

| Model | Source Code | Results |
|---|---|---|
| ResNet50 | [Code](B_Baseline/ResNet50/) | [Results](results/B_Baseline/ResNet50/) |
| Swin Tiny | [Code](B_Baseline/Swin/) | [Results](results/B_Baseline/Swin/) |
| ViT-B/16 | [Code](B_Baseline/ViT/) | [Results](results/B_Baseline/ViT/) |

[Training and validation figures](results/Report_Visualization/B_Baseline/)

### Task C.I – Data Augmentation

The following augmentation methods were investigated:

- ColorJitter
- Random horizontal flip
- ColorJitter and horizontal flip

Weight regularization and early stopping were also implemented.

A total of nine training experiments were conducted.

| Model | Source Code | Results |
|---|---|---|
| ResNet50 | [Code](C1_Data_Augmentation/ResNet50/) | [Results](results/C1_Data_Augmentation/ResNet50/) |
| Swin Tiny | [Code](C1_Data_Augmentation/Swin/) | [Results](results/C1_Data_Augmentation/Swin/) |
| ViT-B/16 | [Code](C1_Data_Augmentation/ViT/) | [Results](results/C1_Data_Augmentation/ViT/) |

[Augmentation comparison figure](results/Report_Visualization/C1_Data_Augmentation/)

### Task C.II – Cutout

Cutout was implemented and evaluated both independently and in combination with other augmentation techniques.

The following combinations were investigated:

- Cutout
- ColorJitter + Cutout
- Horizontal Flip + Cutout
- ColorJitter + Horizontal Flip + Cutout

A total of twelve training experiments were conducted.

| Model | Source Code | Results |
|---|---|---|
| ResNet50 | [Code](C2_Cutout/ResNet50/) | [Results](results/C2_Cutout/ResNet50/) |
| Swin Tiny | [Code](C2_Cutout/Swin/) | [Results](results/C2_Cutout/Swin/) |
| ViT-B/16 | [Code](C2_Cutout/ViT/) | [Results](results/C2_Cutout/ViT/) |

[Cutout comparison figure](results/Report_Visualization/C2_Cutout/)

### Task C.III – Augmentation Visualization

Example images were generated to demonstrate the implementation of the seven augmentation methods and combinations.

- [Visualization scripts](C3_Visualization/)
- [Generated example images](results/C3_Visualization/)

### Task D – Hyperparameter Tuning

Hyperparameter tuning was performed using Ray Tune with the ASHA scheduler.

The investigated hyperparameters were:

| Hyperparameter | Values |
|---|---|
| Learning rate | 0.00001, 0.00005, 0.0001, 0.0005, 0.001 |
| Batch size | 8, 16, 32 |
| Weight decay | 0.0001 (fixed) |
| Maximum epochs | 5 |

Fifteen hyperparameter combinations were evaluated for each model, resulting in a total of 45 tuning trials.

| Model | Source Code | Results | Best Configuration |
|---|---|---|---|
| ResNet50 | [Code](D_Hyperparameter_Tuning/ResNet50/) | [Results](results/D_Hyperparameter_Tuning/ResNet50/) | [Configuration](results/D_Hyperparameter_Tuning/ResNet50/best_config.json) |
| Swin Tiny | [Code](D_Hyperparameter_Tuning/Swin/) | [Results](results/D_Hyperparameter_Tuning/Swin/) | [Configuration](results/D_Hyperparameter_Tuning/Swin/best_config.json) |
| ViT-B/16 | [Code](D_Hyperparameter_Tuning/ViT/) | [Results](results/D_Hyperparameter_Tuning/ViT/) | [Configuration](results/D_Hyperparameter_Tuning/ViT/best_config.json) |

**Figures:**

- [Hyperparameter comparison heatmaps](results/Report_Visualization/D_Hyperparameter_Tuning/d_hyperparameter_heatmaps.pdf)
- [Training and validation curves](results/Report_Visualization/D_Hyperparameter_Tuning/d_best_training_curves.pdf)

---

## 4. Model Testing

The selected model checkpoints were evaluated on the independent Oxford-IIIT Pet test set without data augmentation.

| Evaluation | Source Code | Results |
|---|---|---|
| Baseline and augmentation models | [Code](Testing/test_all_models.py) | [CSV](results/Testing/test_results.csv) |
| Hyperparameter tuned models | [Code](Testing/test_tuned_models.py) | [CSV](results/Testing/tuned_test_results.csv) |
| Classification analysis | [Code](Testing/test_classification_analysis.py) | [Results](results/Testing/Classification_Analysis/) |

[Detailed baseline and augmentation test results](results/Testing/README.md)

### Classification Analysis

Additional classification metrics were calculated for the three tuned models.

The available results include:

- Macro precision, recall, and F1-score
- Class-specific classification metrics
- Confusion matrix data
- Individual test predictions

[Classification summary](results/Testing/Classification_Analysis/classification_summary.csv)

[Breed recall heatmap](results/Report_Visualization/Classification_Analysis/breed_recall_heatmap.pdf)

---

## 5. Overall Results

### Test Accuracy

| Model | Pretrained Baseline (%) | Best Augmentation (%) | Tuned Model (%) | Improvement (pp) |
|---|---:|---:|---:|---:|
| ResNet50 | 90.24 | 90.79 | 91.44 | +1.20 |
| Swin Tiny | 89.94 | 91.44 | 92.15 | +2.21 |
| ViT-B/16 | 82.80 | 85.15 | **92.45** | **+9.65** |

The augmentation column represents the highest observed test accuracy for each model across the augmentation experiments.

Improvement is calculated from the pretrained baseline to the tuned model in percentage points.

### Final Classification Metrics

| Metric | ResNet50 | Swin Tiny | ViT-B/16 |
|---|---:|---:|---:|
| Test Accuracy (%) | 91.44 | 92.15 | **92.45** |
| Test Loss | 0.2766 | **0.2693** | 0.2823 |
| Macro Precision | 0.9176 | 0.9244 | **0.9255** |
| Macro Recall | 0.9139 | 0.9210 | **0.9236** |
| Macro F1-score | 0.9138 | 0.9204 | **0.9229** |

### Number of Experiments

| Experimental Stage | Training Runs |
|---|---:|
| Weight Initialization | 6 |
| Data Augmentation | 9 |
| Cutout | 12 |
| Hyperparameter Tuning | 45 |
| **Total** | **72** |

---

## 6. Report Figures

All scripts used to generate the main experimental result figures are available in [Report_visualization](Report_visualization/).

| Figure | PDF | PNG |
|---|---|---|
| Baseline comparison | [PDF](results/Report_Visualization/B_Baseline/baseline_comparison.pdf) | [PNG](results/Report_Visualization/B_Baseline/baseline_comparison.png) |
| Data augmentation comparison | [PDF](results/Report_Visualization/C1_Data_Augmentation/c1_augmentation_comparison.pdf) | [PNG](results/Report_Visualization/C1_Data_Augmentation/c1_augmentation_comparison.png) |
| Cutout comparison | [PDF](results/Report_Visualization/C2_Cutout/c2_cutout_comparison.pdf) | [PNG](results/Report_Visualization/C2_Cutout/c2_cutout_comparison.png) |
| Hyperparameter heatmaps | [PDF](results/Report_Visualization/D_Hyperparameter_Tuning/d_hyperparameter_heatmaps.pdf) | [PNG](results/Report_Visualization/D_Hyperparameter_Tuning/d_hyperparameter_heatmaps.png) |
| Best tuned training curves | [PDF](results/Report_Visualization/D_Hyperparameter_Tuning/d_best_training_curves.pdf) | [PNG](results/Report_Visualization/D_Hyperparameter_Tuning/d_best_training_curves.png) |
| Breed recall heatmap | [PDF](results/Report_Visualization/Classification_Analysis/breed_recall_heatmap.pdf) | [PNG](results/Report_Visualization/Classification_Analysis/breed_recall_heatmap.png) |

---

## 7. Implementation and Reproducibility

The experiments were implemented in Python using:

- PyTorch
- Torchvision
- Ray Tune
- NumPy
- Matplotlib

All training and evaluation experiments were performed on a CPU.

Training histories, experimental configurations, and evaluation results are provided in CSV and JSON format where available.

The dataset and trained model checkpoints are excluded from the repository due to their size. Running the test scripts requires the corresponding trained checkpoints to be available locally.

The report visualization scripts can regenerate the published result figures from the stored experimental data without retraining the models.

---

## 8. Resources

- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- [PyTorch Classification Models](https://pytorch.org/vision/stable/models.html)
- [PyTorch Hyperparameter Tuning Tutorial](https://docs.pytorch.org/tutorials/beginner/hyperparameter_tuning_tutorial.html)
- [Ray Tune Documentation](https://docs.ray.io/en/latest/tune/index.html)
