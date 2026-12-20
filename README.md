# RSNA Pediatric Bone Age Prediction

A deep learning project exploring pediatric bone age estimation
from hand X-ray images using convolutional neural networks
and transfer learning in PyTorch.

## Project Status

Work in progress — currently experimenting with model fine-tuning.

## Project Objectives

- Predict skeletal age in months from hand radiographs.
- Explore transfer learning using a pretrained ResNet18.
- Evaluate model performance across age groups and sex.
- Investigate whether fine-tuning and additional input
  features improve predictive performance.

## Dataset

The project uses 12,611 images from the training dataset of
the 2017 RSNA Pediatric Bone Age Challenge.

The data has been divided into reproducible subsets:

| Dataset | Images |
|---|---:|
| Training | 10,088 |
| Validation | 1,261 |
| Test | 1,262 |

The test set is reserved for final model evaluation.

[RSNA Pediatric Bone Age Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017)

## Methodology

- Exploratory data analysis
- Image preprocessing and normalization
- Reproducible data splitting
- Median baseline regression
- Transfer learning with ResNet18
- Validation error analysis
- Partial network fine-tuning

## Preliminary Results

| Model | Validation MAE (months) |
|---|---:|
| Median baseline | 33.65 |
| ResNet18 — frozen backbone | 18.64 |
| ResNet18 — partial fine-tuning | In progress |

The initial ResNet18 model achieved a 44.6% reduction
in validation MAE compared with the median baseline.

## Preliminary Findings

- Prediction errors vary across age groups and sex.
- The model performs best in the 10–15 year bone age group.
- Underrepresented age groups exhibit higher prediction errors.
- Differences in training sample counts alone do not fully
  explain subgroup performance.

## Technologies

- Python
- PyTorch and Torchvision
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Google Colab

## Project Roadmap

- [x] Data exploration
- [x] Data preprocessing
- [x] Baseline modelling
- [x] Initial ResNet18 training
- [x] Validation error analysis
- [ ] Model fine-tuning
- [ ] Additional feature integration
- [ ] Final test evaluation
- [ ] Reproducible notebook and documentation

## References

Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al.
The RSNA Pediatric Bone Age Machine Learning Challenge.
Radiology. 2019;290(2):498-503.
https://doi.org/10.1148/radiol.2018180736

## Disclaimer

This project is developed for educational and portfolio
purposes. The model has not been clinically validated
and is not intended for medical diagnosis. Dataset from Kaggle: 
https://www.kaggle.com/datasets/kmader/rsna-bone-age/
