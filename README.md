# Iris Flower Classification using KNN

## Project Overview

This project implements a machine learning classification model to classify Iris flowers into three different species using the K-Nearest Neighbors (KNN) algorithm.

## Dataset

The project uses the built-in Iris dataset from Scikit-learn.

The dataset contains:
- 150 samples
- 4 features
- 3 classes

### Classes
- Setosa
- Versicolor
- Virginica

### Features
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

## Technologies Used

- Python
- Scikit-learn
- Pandas
- Matplotlib
- K-Nearest Neighbors (KNN)

## Project Workflow

1. Load the Iris dataset
2. Split the dataset into training and testing sets
3. Apply feature scaling using StandardScaler
4. Train the KNN classification model
5. Make predictions on test data
6. Evaluate the model using:
   - Accuracy
   - Weighted F1 Score
   - Confusion Matrix

## Model Performance

- Accuracy: 93.33%
- Weighted F1 Score: 93.27%

## Confusion Matrix

The model produced the following confusion matrix:

[[10, 0, 0],
 [0, 10, 0],
 [0, 2, 8]]

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt