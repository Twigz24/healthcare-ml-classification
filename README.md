# Healthcare ML Classification

## Project Overview

A supervised machine learning project exploring breast cancer classification, model reliability, and risk-based decision thresholds in healthcare.

Drawing on my professional experience in radiation oncology, this project prioritizes malignant sample detection while investigating the trade-offs between sensitivity, specificity, and overall classification performance.

## Dataset

Wisconsin Diagnostic Breast Cancer dataset:

- 569 labeled samples
- 30 numerical input features
- 212 malignant and 357 benign samples
- No missing values
- Binary classification: malignant or benign

## Technologies

Python, scikit-learn, pandas, NumPy, SciPy, and Git.

## Methodology

- Exploratory data analysis
- Stratified 80/20 training and testing split
- Feature standardization using StandardScaler
- Logistic regression and Random Forest classification
- Five-fold stratified cross-validation
- Classification threshold optimization
- ROC AUC evaluation
- Feature coefficient and misclassification analysis

Feature standardization is performed within machine learning pipelines during comparative cross-validation to prevent data leakage between training and validation folds.

## Model Performance

The initial logistic regression model achieved 98.25% accuracy on the held-out test dataset of 114 samples, with one false negative and one false positive.

Further evaluation was conducted using out-of-fold predictions from the training dataset.

| Model | Threshold | Accuracy | Sensitivity | Specificity | ROC AUC | FN | FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.50 | 97.80% | 96.47% | 98.60% | 0.9954 | 6 | 4 |
| Logistic Regression | 0.30 | 97.14% | 98.24% | 96.49% | 0.9954 | 3 | 10 |
| Random Forest | 0.50 | 96.26% | 95.29% | 96.84% | 0.9886 | 8 | 9 |
| Random Forest | 0.30 | 94.73% | 98.24% | 92.63% | 0.9886 | 3 | 21 |

FN = False Negatives; FP = False Positives.

### Classification Threshold Optimization

Reducing the logistic regression classification threshold from 0.50 to 0.30 resulted in:

- A 50% reduction in false negatives.
- Sensitivity increasing from 96.47% to 98.24%.
- Specificity decreasing from 98.60% to 96.49%.

The provisional 0.30 threshold prioritizes malignant sample detection while maintaining high specificity.

### Model Comparison

A Random Forest classifier containing 200 decision trees was evaluated using identical cross-validation splits.

Despite its greater complexity, Random Forest did not outperform logistic regression. At the 0.30 threshold, both models achieved identical sensitivity, but Random Forest produced 21 false positives compared with 10 for logistic regression.

Logistic regression remains the leading candidate among the configurations evaluated.

## Error Analysis

Both algorithms incorrectly classified the same three malignant samples at the 0.30 threshold.

| Sample Index | Logistic Regression Malignancy Score | Random Forest Malignancy Score |
| ---: | ---: | ---: |
| 40 | 9.15% | 5.50% |
| 135 | 16.92% | 0.00% |
| 297 | 0.21% | 3.50% |

Selected feature averages from these misclassified samples were compared against the malignant and benign populations.

| Feature | False Negatives | Malignant | Benign |
| --- | ---: | ---: | ---: |
| Worst Texture | 29.0033 | 29.2768 | 23.4824 |
| Radius Error | 0.3734 | 0.5947 | 0.2822 |
| Worst Concave Points | 0.0920 | 0.1828 | 0.0728 |
| Worst Area | 665.0333 | 1396.7712 | 554.2316 |
| Worst Radius | 14.5933 | 20.9671 | 13.3201 |

Four of the five selected feature averages more closely resembled the benign population, suggesting potential overlap in characteristics between malignant and benign samples.

These observations provide insight into model limitations but do not establish the exact cause of individual classification errors.

### Ensemble Learning Considerations

Combining logistic regression and Random Forest was considered as a potential method for improving sensitivity.

However, because both algorithms misclassified the same three malignant samples, combining predictions using an OR rule or probability averaging at the existing threshold would not recover these samples.

Additional algorithm evaluation was therefore prioritized over ensemble implementation.

## Key Findings

- High classification accuracy alone is insufficient for evaluating healthcare-focused machine learning models.
- Classification thresholds can be adjusted to prioritize sensitivity while balancing false positives.
- More complex algorithms do not necessarily outperform simpler models.
- Models can produce incorrect predictions with high apparent confidence.
- Individual error analysis reveals limitations that aggregate performance metrics may conceal.
- Model selection should be driven by empirical evidence rather than algorithm complexity.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python data_exploration.py
python train_model.py
python cross_validation.py
python threshold_analysis.py
python error_analysis.py
python model_comparison.py
```

## Limitations

This project uses a relatively small public dataset without external clinical validation. Model hyperparameters, probability calibration, and classification thresholds require further evaluation.

The initial held-out test dataset has already been evaluated, so additional independent validation is necessary to assess final model generalizability.

## Disclaimer

This project is intended for educational and research purposes only. It is not clinically validated or intended for medical diagnosis.

## Author

**Troy E. Wigmore**

Radiation Therapist III | Computer Science Student | U.S. Army Veteran

Exploring the intersection of healthcare, software engineering, and artificial intelligence to develop technology-driven solutions that improve healthcare and positively impact people's lives.