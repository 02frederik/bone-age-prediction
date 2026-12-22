# RSNA Pediatric Bone Age Prediction

This project investigates how deep learning can be used to estimate skeletal age from pediatric hand X-rays. My aim was to work through a complete machine learning workflow, from preparing the data and establishing a baseline to training, evaluating and investigating the limitations of a model.

The final model combines image features from a pretrained ResNet18 with the recorded sex of the patient. It achieved a mean absolute error (MAE) of **13.14 months on the internal held-out test set**.

## Dataset

I used the [RSNA Bone Age dataset on Kaggle](https://www.kaggle.com/datasets/kmader/rsna-bone-age), which contains 12,611 images from the original RSNA training cohort. Each observation contains an image ID, reference bone age in months and a binary sex variable (`male`).

I created my own random 80/10/10 split using a fixed seed of 42:

| Split | Images | Purpose |
| --- | ---: | --- |
| Training | 10,088 | Model training |
| Validation | 1,261 | Model selection and error analysis |
| Internal test | 1,262 | Final evaluation |

Bone age refers to the reference skeletal age in the dataset, not necessarily the child's chronological age. The test set in this project is an internal split, not the official RSNA challenge test set.

## Methodology

### 1. Image preprocessing

I padded the images to a square before resizing them to 224 × 224 pixels to preserve the original aspect ratio of the hand. Resizing directly to a square could distort the shape and proportions of the bones, which may contain useful information for bone age prediction.

Pixel intensities were scaled to [0, 1], the grayscale channel was repeated three times, and ImageNet normalization was applied to match the pretrained model's input format. Bone age was also standardized using only the training-set mean and standard deviation.

### 2. Baseline and transfer learning

I first calculated the median bone age of the training set and used it as a constant prediction for every validation observation. Since the median minimizes absolute error among constant predictions, this gave me a meaningful baseline before introducing a neural network.

I chose ResNet18 with ImageNet-pretrained weights because I wanted a manageable architecture that allowed me to iterate within the computational constraints of Google Colab. My objective was not to reproduce the winning RSNA solution or achieve the lowest possible MAE, but to understand and investigate how different modeling decisions affected performance.

Initially, I froze the backbone and trained a new linear regression head. I then unfroze the final residual stage (`layer4`) and fine-tuned it with a lower learning rate than the head. Model training used Adam and mean squared error (MSE) on standardized bone age; evaluation used MAE in months.

### 3. Multimodal learning

After analyzing errors by age group and recorded sex, I investigated whether including sex as an additional input could improve predictions.

The fine-tuned image encoder produced 512 features per image. I concatenated these with the binary sex feature and trained a linear regression head with 513 inputs. The encoder remained frozen, and its image features were cached so that training the new head did not require repeatedly processing the images through ResNet18.

To distinguish the effect of adding sex from the effect of simply training the head for longer, I also trained an image-only control with the same initial image weights, batches, learning rate and training budget. Its additional input was set to zero instead of using the recorded sex.

## Results

All model comparisons below use the same internal validation set.

| Model | Validation MAE (months) |
| --- | ---: |
| Median baseline | 33.65 |
| ResNet18 with frozen backbone | 18.64 |
| Partially fine-tuned ResNet18 | 14.64 |
| Image-only control | 14.51 |
| Image + sex (multimodal ResNet18) | **13.28** |

The multimodal model reduced validation MAE by approximately **60.5% compared with the median baseline** and by **8.5% compared with the matched image-only control**.

The multimodal model was selected using validation performance and subsequently evaluated on the reserved internal test set:

- **Final test MAE:** 13.14 months
- **Test images:** 1,262

These are the recorded results of my original experiment. Running the cleaned notebook produces a new training run and may yield different results.

## Error analysis

I wanted to understand where the model struggled rather than evaluate it solely on average MAE.

- Errors were generally higher for the youngest and oldest bone age groups. The model tended to overestimate lower bone ages and underestimate higher bone ages.
- Including the recorded sex improved overall validation MAE, but not every age/sex subgroup benefited.
- Visual inspection of low- and high-error validation examples suggested that brightness, orientation and framing might affect predictions. One high-error image appeared visually unremarkable, so image appearance alone could not explain every error.

To investigate brightness and contrast more systematically, I analyzed 254 validation images of female subjects with bone ages in the 5–10-year group. The highest brightness quartile had an MAE of 17.01 months, compared with 11.85 months in the medium-low quartile. The relationship between global contrast and error was less consistent.

These are exploratory observations from one subgroup. The brightness and contrast measures also include background, padding and image markers, and the analysis does not establish a causal relationship.

## Limitations and future work

The model was evaluated on one internal split and has not been externally or clinically validated. Some age/sex subgroups contain relatively few observations. The linear regression output also produced two negative bone age predictions on the test set; these were not clipped or excluded from the reported MAE.

Potential extensions include targeted image augmentation, contrast enhancement, hand segmentation, image alignment, alternative architectures and more complex multimodal fusion. Repeated experiments and external evaluation would be necessary to investigate whether these changes improve generalization.

This is an educational portfolio project, not a medical diagnostic tool.

## How to run

1. Download the dataset separately from the [Kaggle dataset page](https://www.kaggle.com/datasets/kmader/rsna-bone-age) and follow its applicable access and usage terms.
2. Open [bone_age_prediction.ipynb](bone_age_prediction.ipynb) in Google Colab or Jupyter.
3. Install the dependencies listed in `requirements.txt`. For PyTorch and Torchvision, select compatible CPU or GPU builds using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).
4. Set the project paths in the notebook's first code cell, or place the downloaded ZIP at `data/rsna-bone-age.zip` relative to the project root.
5. Run the cells in order. Each new run creates a separate directory for its checkpoints and results.

Most of the original training was conducted with a free NVIDIA T4 GPU on Google Colab. Image-based training can take several hours, whereas cached-feature head training can run on a CPU. The notebook contains the recorded aggregate results, so retraining is not needed to review the project.

The source dataset, individual prediction records, cached features and model checkpoints are not included in this repository.

## Data attribution

- RSNA Pediatric Bone Age Challenge (2017): [challenge information and data access](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017).
- [RSNA Bone Age dataset – Kaggle mirror](https://www.kaggle.com/datasets/kmader/rsna-bone-age).
- Halabi, S. S., Prevedello, L. M., Kalpathy-Cramer, J., et al. (2019). *The RSNA Pediatric Bone Age Machine Learning Challenge.* Radiology, 290(2), 498–503. [doi:10.1148/radiol.2018180736](https://doi.org/10.1148/radiol.2018180736).
