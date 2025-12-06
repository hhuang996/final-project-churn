# Customer Churn Prediction

This repository contains my final project for the Customer Churn Prediction assignment.
The goal is to build a reproducible, production-style machine learning pipeline that loads data, cleans it, performs feature engineering, trains multiple models, evaluates them, and generates submission files—all controlled through a single entry point (main.py).

This project demonstrates software-engineering-quality organization using modular Python packages in src/.


## Purpose

The objective of the project is to predict whether a customer will churn based on demographic information, service usage patterns, subscription details, and account behavior.


## Project layout

```
.
├── main.py                           # Entry point running the entire ML pipeline
├── requirements.txt                  # Python dependencies

├── data/
│   ├── processed/                    # Cleaned outputs + submission CSV files
│   │   ├── submission_baseline.csv
│   │   ├── submission_decision_tree.csv
│   │   ├── submission_knn.csv
│   │   └── submission_knn_k21.csv
│   └── raw/                          # Original datasets
│       ├── train.csv
│       └── test.csv

├── notebooks/
│   └── customer_churn_analysis.ipynb # Prototyping + exploratory analysis only

└── src/
    ├── data/
    │   ├── load_data.py              # Load raw CSVs
    │   ├── preprocess.py             # Full cleaning and feature engineering
    │   └── split_data.py             # Train/validation/test splitting

    ├── features/                     # (Future expansion — custom feature builders)
    │   └── (empty)

    ├── models/
    │   ├── baseline_model.py         # Simple weighted baseline model
    │   ├── knn_model.py              # k-NN training and prediction
    │   ├── decision_tree_model.py    # Decision tree model training
    │   └── train_model.py            # Shared model utilities

    ├── utils/                        # (Optional helper functions)
    │   └── (empty)

    └── visualization/
        ├── eda.py                    # EDA plots (distributions, correlations)
        └── performance.py            # ROC curves, confusion matrices, metrics
```


`main.py` imports all required components from `src/` and executes the end-to-end ML workflow.
Notebooks are used only for experimentation and are not the main execution entry point.


## Running the example

Install dependencies and run the full pipeline:
    pip install -r requirements.txt
    python main.py

This will:
- Load raw training data
- Clean and engineer features
- Generate EDA visualizations
- Split the data into train, validation, and test sets
- Train the Baseline, k-NN, and Decision Tree models
- Evaluate all models with ROC curves and confusion matrices
- Generate submission files inside `data/processed/`

All plots will appear interactively when the script runs.


## Notes
The project is structured to mimic real production ML workflows.
- All results, metrics, and submission outputs come from running main.py.
- Additional models (Random Forest, XGBoost, etc.) could be added easily under src/models/.