import json
import pickle
import os
from datetime import datetime
from itertools import combinations

import pandas as pd
import numpy as np

import statsmodels.api as sm
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb

from modelcalcs.helpers.plotting_helpers import feature_importance_table, plot_auc_curves

# Grid search configuration
FEATURE_POOL = []
MIN_FEATURES = 2
MAX_FEATURES = 4

HYPERPARAMETERS = {
    'XGBoost': [
        {'max_depth': 3, 'learning_rate': 0.1, 'n_estimators': 100},
        {'max_depth': 3, 'learning_rate': 0.05, 'n_estimators': 100},
        {'max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 100},
        {'max_depth': 5, 'learning_rate': 0.05, 'n_estimators': 100},
    ]
}

def build_lr_candidates(feature_combos, target, train_df, val_df, test_df, random_state):
    """Grid search for Logistic Regression."""
    candidates = []
    best = {'score': -1, 'results': None}
    
    for features in feature_combos:
        datasets = {
            "train": (train_df[features], train_df[target]),
            "validation": (val_df[features], val_df[target]),
            "test": test_df[features],
        }
        lr_results = build_logistic_regression_statsmodels(datasets)
        lr_val_acc = lr_results['Validation Accuracy']
        
        candidates.append({
            'Features': str(features),
            'Hyperparameters': '{}',
            'Val Accuracy': lr_val_acc,
            'Test Accuracy': lr_results['Test Accuracy'],
        })
        
        if lr_val_acc > best['score']:
            best = {'score': lr_val_acc, 'results': (features, lr_results)}
    
    return candidates, best


def build_xgb_candidates(feature_combos, target, train_df, val_df, test_df, random_state):
    """Grid search for XGBoost."""
    candidates = []
    best = {'score': -1, 'results': None}
    
    for features in feature_combos:
        datasets = {
            "train": (train_df[features], train_df[target]),
            "validation": (val_df[features], val_df[target]),
            "test": test_df[features],
        }
        
        for hparams in HYPERPARAMETERS['XGBoost']:
            xgb_hparams = {**hparams, 'random_state': random_state}
            model = xgb.XGBClassifier(**xgb_hparams)
            xgb_results = build_model_sklearn(model, datasets)
            xgb_val_acc = xgb_results['Validation Accuracy']
            
            candidates.append({
                'Features': str(features),
                'Hyperparameters': str(hparams),
                'Val Accuracy': xgb_val_acc,
                'Test Accuracy': xgb_results['Test Accuracy'],
            })
            
            if xgb_val_acc > best['score']:
                best = {'score': xgb_val_acc, 'results': (features, xgb_results)}
    
    return candidates, best

def build_model_sklearn(model, datasets):
    X_train, y_train = datasets['train']
    X_val, y_val = datasets['validation']
    X_test = datasets['test']

    model.fit(X=X_train, y=y_train)

    val_preds = model.predict(X_val)
    test_preds = model.predict(X_test)
    
    val_proba = model.predict_proba(X_val)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]

    return {
        "Model": model,
        "Hyperparameters": model.get_params(),
        "Validation Accuracy": accuracy_score(y_val, val_preds),
        "Validation Classification Report": classification_report(y_val, val_preds, output_dict=True),
        "Validation Predictions": val_preds,
        "Test Predictions": test_preds,
        "Validation Probabilities": val_proba,
        "Test Probabilities": test_proba,
        "Validation Truth": y_val,
    }


def build_logistic_regression_statsmodels(datasets):
    """Build logistic regression using statsmodels for automatic p-values and statistics."""
    X_train, y_train = datasets['train']
    X_val, y_val = datasets['validation']
    X_test = datasets['test']
    
    # Add constant (intercept) for statsmodels
    X_train_sm = sm.add_constant(X_train)
    X_val_sm = sm.add_constant(X_val)
    X_test_sm = sm.add_constant(X_test)
    
    # Fit logistic regression
    logit_model = sm.Logit(y_train, X_train_sm)
    results = logit_model.fit(disp=0)
    
    # Get predictions
    val_preds_proba = results.predict(X_val_sm)
    test_preds_proba = results.predict(X_test_sm)
    val_preds = (val_preds_proba > 0.5).astype(int)
    test_preds = (test_preds_proba > 0.5).astype(int)
    
    return {
        "Model": results,
        "Hyperparameters": {},
        "Validation Accuracy": accuracy_score(y_val, val_preds),
        "Validation Classification Report": classification_report(y_val, val_preds, output_dict=True),
        "Validation Predictions": val_preds,
        "Test Predictions": test_preds,
        "Validation Probabilities": val_preds_proba,
        "Test Probabilities": test_preds_proba,
        "Validation Truth": y_val,
    }


def export_results(results, output_dir, generate_visualizations=True):
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare metrics dict (exclude model objects for JSON)
    metrics = {}
    metrics['Target'] = results.get('Target')
    
    for model_name in ['Logistic Regression', 'XGBoost']:
        if model_name in results:
            model_results = results[model_name]
            metrics[model_name] = {
                k: v for k, v in model_results.items() if k != "Model" 
                and k not in ["Validation Predictions", "Test Predictions", "Validation Probabilities", "Test Probabilities", "Validation Truth", "Test Truth"]
            }
            # Save model object separately
            model = model_results["Model"]
            model_file = f"{output_dir}/{model_name.lower().replace(' ', '_')}_model.pkl"
            with open(model_file, "wb") as f:
                pickle.dump(model, f)
    
    # Generate and save logistic regression coefficient table
    if 'Logistic Regression' in results:
        lr_model = results['Logistic Regression']['Model']
        
        coef_df = lr_model.summary2().tables[1].reset_index().rename(columns={'index': 'Feature', 'Coef.': 'Coefficient', 'Std.Err.': 'Std Error', 'z': 'Z-Score', 'P>|z|': 'P-Value'})
        coef_df['Significant'] = ['***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '' for p in coef_df['P-Value']]
        coef_csv = f"{output_dir}/logistic_regression_coefficients.csv"
        coef_df.to_csv(coef_csv, index=False)
        print("\nLogistic Regression Coefficients:")
        print(coef_df.to_string(index=False))
    
    # Generate feature importance for each model
    for model_name in ['Logistic Regression', 'XGBoost']:
        if model_name in results:
            features = results[model_name].get('Features')
            if features is not None:
                importance_df = feature_importance_table(results[model_name], features, model_name, output_dir)
                importance_csv = f"{output_dir}/{model_name.lower().replace(' ', '_')}_feature_importance.csv"
                importance_df.to_csv(importance_csv, index=False)
                print(f"\n{model_name} Feature Importance:")
                print(importance_df.to_string(index=False))
    
    if generate_visualizations:
        # Plot AUC curves
        print("\n\nGenerating AUC curves...")
        plot_auc_curves(results, output_dir)
        
    
    # Save metrics as JSON (handle NaN values)
    metrics_file = f"{output_dir}/results.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=4, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    
    return output_dir