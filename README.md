# Alzheimer's Disease Prediction Model

Comparative analysis of machine learning algorithms for medical diagnostic prediction. This repository contains the R implementation used to benchmark different classification models.

## Overview
This project evaluates the performance of three different classification models in predicting Alzheimer's disease diagnosis based on clinical patient data. The analysis focuses on comparative performance metrics and feature importance.

## Models Implemented
- **Artificial Neural Networks (ANN)**
- **Random Forest (RF)**
- **Decision Trees (C5.0)**

## Methodology
1. **Data Preprocessing:** Feature encoding, categorical to numerical conversion, and normalization.
2. **Benchmarking:** 5-fold cross-validation approach to ensure model reliability.
3. **Performance Metrics:** Accuracy, Sensitivity, Specificity.

## Key Findings
- Random Forest demonstrated superior robustness in predictive accuracy.
- Feature importance analysis identified key clinical indicators for diagnostic prediction.

## Requirements
- R libraries: `caret`, `neuralnet`, `randomForest`, `C50`, `pROC`, `ggplot2`.
