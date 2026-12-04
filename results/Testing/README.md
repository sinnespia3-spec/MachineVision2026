# Test Results

All 27 models were evaluated on the Oxford-IIIT Pet test dataset containing 3,669 images.

## Test Accuracy (%)

| Method | ResNet50 | Swin | ViT |
|---|---:|---:|---:|
| Random baseline | 15.32 | 2.73 | 3.84 |
| Pretrained baseline | 90.24 | 89.94 | 82.80 |
| ColorJitter | **90.79** | 89.10 | 81.55 |
| Flip | 88.63 | 88.63 | **85.15** |
| Cutout | 89.72 | 90.35 | 83.18 |
| ColorJitter + Flip | 89.51 | 91.01 | 84.11 |
| ColorJitter + Cutout | 89.48 | 89.21 | 82.94 |
| Flip + Cutout | 89.97 | **91.44** | 84.33 |
| ColorJitter + Flip + Cutout | 90.49 | 90.81 | 83.92 |

## Test Loss

| Method | ResNet50 | Swin | ViT |
|---|---:|---:|---:|
| Random baseline | 3.0158 | 3.6176 | 3.5745 |
| Pretrained baseline | 0.3600 | 0.3276 | 0.5661 |
| ColorJitter | 0.3641 | 0.3823 | 0.6628 |
| Flip | 0.3710 | 0.4096 | **0.4894** |
| Cutout | 0.3469 | 0.3336 | 0.6169 |
| ColorJitter + Flip | 0.3679 | 0.3243 | 0.5399 |
| ColorJitter + Cutout | 0.3401 | 0.3432 | 0.6031 |
| Flip + Cutout | 0.3689 | 0.3146 | 0.5139 |
| ColorJitter + Flip + Cutout | **0.3066** | **0.3013** | 0.5912 |

Bold values indicate the best observed result for each model.

## Visualization

![Test Accuracy Comparison](test_comparison.png)

## Original Data

- [Complete test results (CSV)](test_results.csv)
- [Test evaluation code](../../Testing/test_all_models.py)

Values in the tables are rounded for readability.
The original CSV file retains full numerical precision.

This README is automatically generated from the original CSV file.


## Overall Ranking

All experiments ranked by test accuracy.

| Rank | Model | Method | Best Epoch | Test Accuracy (%) | Test Loss | Test Time (s) |
|---:|---|---|---:|---:|---:|---:|
| 1 | Swin | Flip + Cutout | 5 | 91.44 | 0.3146 | 240.4 |
| 2 | Swin | ColorJitter + Flip | 6 | 91.01 | 0.3243 | 187.9 |
| 3 | Swin | ColorJitter + Flip + Cutout | 4 | 90.81 | 0.3013 | 237.4 |
| 4 | ResNet50 | ColorJitter | 7 | 90.79 | 0.3641 | 152.5 |
| 5 | ResNet50 | ColorJitter + Flip + Cutout | 3 | 90.49 | 0.3066 | 150.3 |
| 6 | Swin | Cutout | 4 | 90.35 | 0.3336 | 229.3 |
| 7 | ResNet50 | Pretrained | 6 | 90.24 | 0.3600 | 233.6 |
| 8 | ResNet50 | Flip + Cutout | 5 | 89.97 | 0.3689 | 199.2 |
| 9 | Swin | Pretrained | 2 | 89.94 | 0.3276 | 228.7 |
| 10 | ResNet50 | Cutout | 3 | 89.72 | 0.3469 | 174.5 |
| 11 | ResNet50 | ColorJitter + Flip | 5 | 89.51 | 0.3679 | 175.0 |
| 12 | ResNet50 | ColorJitter + Cutout | 3 | 89.48 | 0.3401 | 151.5 |
| 13 | Swin | ColorJitter + Cutout | 3 | 89.21 | 0.3432 | 232.5 |
| 14 | Swin | ColorJitter | 4 | 89.10 | 0.3823 | 210.8 |
| 15 | ResNet50 | Flip | 3 | 88.63 | 0.3710 | 200.0 |
| 16 | Swin | Flip | 6 | 88.63 | 0.4096 | 185.4 |
| 17 | ViT | Flip | 2 | 85.15 | 0.4894 | 543.7 |
| 18 | ViT | Flip + Cutout | 2 | 84.33 | 0.5139 | 442.9 |
| 19 | ViT | ColorJitter + Flip | 3 | 84.11 | 0.5399 | 541.5 |
| 20 | ViT | ColorJitter + Flip + Cutout | 7 | 83.92 | 0.5912 | 563.6 |
| 21 | ViT | Cutout | 4 | 83.18 | 0.6169 | 465.9 |
| 22 | ViT | ColorJitter + Cutout | 4 | 82.94 | 0.6031 | 567.3 |
| 23 | ViT | Pretrained | 1 | 82.80 | 0.5661 | 546.9 |
| 24 | ViT | ColorJitter | 5 | 81.55 | 0.6628 | 449.3 |
| 25 | ResNet50 | Random | 20 | 15.32 | 3.0158 | 193.6 |
| 26 | ViT | Random | 16 | 3.84 | 3.5745 | 473.3 |
| 27 | Swin | Random | 12 | 2.73 | 3.6176 | 231.6 |
