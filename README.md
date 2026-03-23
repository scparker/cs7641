# CS7641 - Supervised Learning

A comprehensive supervised learning assignment for Georgia Tech's CS7641 Machine Learning course. This project implements and analyzes five major machine learning algorithms across four real-world datasets, evaluating performance using accuracy, bias-variance analysis, and computational metrics.

## Algorithms Implemented

- **Decision Trees** - with pruning and depth analysis
- **AdaBoost** - ensemble boosting method
- **Support Vector Machines (SVM)**
- **Artificial Neural Networks** - implemented with TensorFlow/Keras
- **k-Nearest Neighbors (kNN)**

## Datasets

| Dataset | Records | Task |
|---|---|---|
| Bank Marketing | 45,212 | Predict term deposit subscription |
| Occupancy Detection | 8,144 | Detect room occupancy from sensor data |
| Phishing Websites | ~11,000 | Classify websites as phishing or legitimate |
| Spam Email | 4,601 | Classify emails as spam or not spam |

## Structure

```
Supervised Learning/
├── supervised_learning.py     # Dataset loader utilities
├── DecisionTrees*.ipynb       # Decision tree analysis notebooks
├── Adaboost*.ipynb            # AdaBoost analysis notebooks
├── SVM.ipynb                  # SVM analysis notebook
├── ArtificalNeuralNetworks.ipynb  # Neural network analysis notebook
└── datasets/                  # Raw data files (bank, occupancy, phishing, spam)
```

## Dependencies

- Python 3
- scikit-learn
- TensorFlow / Keras
- pandas, numpy, matplotlib
- liac-arff (ARFF file parsing)
- ipywidgets

## Usage

Open any `.ipynb` notebook in Jupyter and run all cells. Each notebook loads its dataset via `supervised_learning.py`, trains the model, and produces accuracy/timing/memory plots.

All datasets use a 65% train / 35% test split.
