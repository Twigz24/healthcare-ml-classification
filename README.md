Healthcare ML Classification

Project Overview

A supervised machine learning project exploring breast cancer classification, model reliability, and risk-based decision thresholds in healthcare.

Dataset

Wisconsin Diagnostic Breast Cancer dataset:

569 labeled samples

30 numerical input features

Binary classification: malignant or benign

Technologies

Python, scikit-learn, pandas, NumPy, SciPy, and Git.

Methodology

Exploratory data analysis

Stratified 80/20 training and testing split

Feature standardization

Logistic regression

Five-fold stratified cross-validation

Classification threshold analysis

Results

Metric

Default Threshold (0.50)

Selected Threshold (0.30)

Accuracy

97.80%

97.14%

Sensitivity

96.47%

98.24%

Specificity

98.60%

96.49%

False Negatives

6

3

False Positives

4

10

Results are based on out-of-fold predictions from the training dataset.

The provisional 0.30 threshold reduced false negatives by 50%, prioritizing malignant sample detection while maintaining high specificity.

Installation

pip install -r requirements.txt

Usage

python data_exploration.py
python train_model.py
python cross_validation.py
python threshold_analysis.py

Future Development

Model error analysis

Random forest model comparison

Additional validation

REST API development

Automated testing

CI/CD integration

Disclaimer

This project is intended for educational and research purposes only. It is not clinically validated or intended for medical diagnosis.

Author

Troy E. Wigmore

Radiation Therapist III | Computer Science Student | U.S. Army Veteran

Exploring the intersection of healthcare, software engineering, and artificial intelligence.