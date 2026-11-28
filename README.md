# Introduction to Artificial Intelligence and Machine Learning – Assignments

Assignments from the course **Introduction to Artificial Intelligence and Machine Learning**, part of the M.Sc. AI and Automation programme at University West, Sweden. They cover the full supervised and unsupervised workflow: data preparation, regression, classification, clustering and neural-network hyperparameter tuning, using scikit-learn and TensorFlow/Keras.

## Projects

| # | File | Topic | Methods |
|---|------|-------|---------|
| 2 | `Assignment_2py.ipynb`, `assignment_2.py` | California housing: data preparation and first models | Stratified split on income groups, imputation, one-hot encoding, scikit-learn pipelines |
| 3 | `Assignment_3_updated.ipynb` | California housing: regression model selection and tuning | Linear Regression, Decision Tree, Random Forest, SVR; GridSearchCV and RandomizedSearchCV; 5-fold cross-validation |
| 4 | `Assignment-4.py` | MNIST digit classification | SGD, Random Forest, KNN; cross-validation, confusion matrix, learning curves |
| 5 | `Assignment-5-Group-14.py` | MNIST: comparing classifiers (group work, Group 14) | SVM (linear, polynomial, RBF), KNN, SGD, Random Forest; precision, recall, F1, model comparison plots |
| 6 | `Assignment-6.py` | Clustering California housing by location and income | K-Means with silhouette analysis (K = 2–10), DBSCAN parameter sweep and heatmap |
| 7 | `Assignment-7-updated.py` | MNIST multilayer perceptron | Baseline deep MLP (512-256-128), hyperparameter tuning with Keras Tuner (layers, units, learning rate, batch size), early stopping, convergence and loss curves |

## Results highlight: housing price regression (Assignment 3)

Cross-validated RMSE on the training set (lower is better):

| Model | CV RMSE (USD) |
|-------|---------------|
| Linear Regression | 69,204 |
| Decision Tree (tuned) | 69,081 |
| SVR (tuned, RBF kernel) | 58,165 |
| **Random Forest (tuned)** | **49,786** |

The tuned Random Forest (`n_estimators=30`, `max_features=8`) was the best model, with an RMSE of about **47,860** on the held-out test set.

## How to run

```bash
pip install -r requirements.txt

# Python scripts
python Assignment-6.py

# Notebooks
jupyter notebook Assignment_3_updated.ipynb
```

`housing.csv` (California housing dataset) is included. MNIST is downloaded automatically by scikit-learn or Keras on first run.

## Tech stack

Python · pandas · NumPy · scikit-learn · TensorFlow / Keras · Keras Tuner · matplotlib · seaborn · Jupyter
