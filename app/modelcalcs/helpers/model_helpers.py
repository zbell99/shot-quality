import json
import pickle
import os
from datetime import datetime
from itertools import combinations

import pandas as pd
import numpy as np

import statsmodels.api as sm
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import xgboost as xgb

from app.modelcalcs.helpers.plotting_helpers import feature_importance_table, plot_auc_curves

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
            "train": (train_df['ShotId'], train_df[features], train_df[target]),
            "validation": (val_df['ShotId'], val_df[features], val_df[target]),
            "test": (test_df['ShotId'], test_df[features]),
        }
        lr_results = build_logistic_regression_statsmodels(datasets)
        lr_val_acc = lr_results['Validation Accuracy']
        
        candidates.append({
            'Features': str(features),
            'Hyperparameters': '{}',
            'Val Accuracy': lr_val_acc,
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
            "train": (train_df['ShotId'], train_df[features], train_df[target]),
            "validation": (val_df['ShotId'], val_df[features], val_df[target]),
            "test": (test_df['ShotId'], test_df[features]),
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
            })
            
            if xgb_val_acc > best['score']:
                best = {'score': xgb_val_acc, 'results': (features, xgb_results)}
    
    return candidates, best

def build_model_sklearn(model, datasets):
    train_shot_ids, X_train, y_train = datasets['train']
    val_shot_ids, X_val, y_val = datasets['validation']
    test_shot_ids, X_test = datasets['test']
    
    # Convert to numeric types (handles object dtypes from CSV loading)
    X_train = X_train.astype(float)
    X_val = X_val.astype(float)
    X_test = X_test.astype(float)
    y_train = y_train.astype(float)
    y_val = y_val.astype(float)

    model.fit(X=X_train, y=y_train)

    val_preds = model.predict(X_val)
    test_preds = model.predict(X_test)
    
    train_proba = model.predict_proba(X_train)[:, 1]
    val_proba = model.predict_proba(X_val)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]

    return {
        "Model": model,
        "Hyperparameters": model.get_params(),
        "Validation Accuracy": accuracy_score(y_val, val_preds),
        "Validation Classification Report": classification_report(y_val, val_preds, output_dict=True),
        "Validation Predictions": val_preds,
        "Test Predictions": test_preds,
        "Training Probabilities": list(zip(train_shot_ids, train_proba)),
        "Validation Probabilities": list(zip(val_shot_ids, val_proba)),
        "Test Probabilities": list(zip(test_shot_ids, test_proba)),
        "Validation Truth": y_val,
    }


def build_logistic_regression_statsmodels(datasets):
    """Build logistic regression using statsmodels for automatic p-values and statistics."""
    train_shot_ids, X_train, y_train = datasets['train']
    val_shot_ids, X_val, y_val = datasets['validation']
    test_shot_ids, X_test = datasets['test']
    
    # Convert to numeric types (handles object dtypes from CSV loading)
    X_train = X_train.astype(float)
    X_val = X_val.astype(float)
    X_test = X_test.astype(float)
    y_train = y_train.astype(float)
    y_val = y_val.astype(float)
    
    # Add constant (intercept) for statsmodels
    X_train_sm = sm.add_constant(X_train)
    X_val_sm = sm.add_constant(X_val)
    X_test_sm = sm.add_constant(X_test)
    
    # Fit logistic regression
    logit_model = sm.Logit(y_train, X_train_sm)
    results = logit_model.fit(disp=0)
    
    # Get predictions
    train_preds_proba = results.predict(X_train_sm)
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
        "Training Probabilities": list(zip(train_shot_ids, train_preds_proba)),
        "Validation Probabilities": list(zip(val_shot_ids, val_preds_proba)),
        "Test Probabilities": list(zip(test_shot_ids, test_preds_proba)),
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
                'Validation Accuracy': model_results.get('Validation Accuracy'),
                'Validation Classification Report': model_results.get('Validation Classification Report'),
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

    # Save test predictions and probabilities for each model
    for model_name in ['Logistic Regression', 'XGBoost']:
        if model_name in results:
            model_results = results[model_name]
            train_proba_list = model_results.get('Training Probabilities')
            val_proba_list = model_results.get('Validation Probabilities')
            #combine train and val probabilities for a single CSV
            combined_proba_list = []
            combined_proba_list.extend(train_proba_list)
            combined_proba_list.extend(val_proba_list)
            proba_df = pd.DataFrame(combined_proba_list, columns=['ShotId', 'shot_quality_probability'])
            proba_csv = f"{output_dir}/{model_name.lower().replace(' ', '_')}_train_val_probabilities.csv"
            proba_df.to_csv(proba_csv, index=False)
            print(f"\n{model_name} Training and Validation Probabilities saved to: {proba_csv}")

            test_proba_list = model_results.get('Test Probabilities')
            if test_proba_list is not None:
                test_df = pd.DataFrame(test_proba_list, columns=['ShotId', 'shot_quality_probability'])
                test_csv = f"{output_dir}/{model_name.lower().replace(' ', '_')}_test_predictions.csv"
                test_df.to_csv(test_csv, index=False)
                print(f"\n{model_name} Test Probabilities saved to: {test_csv}")
    
    if generate_visualizations:
        # Plot AUC curves
        print("\n\nGenerating AUC curves...")
        plot_auc_curves(results, output_dir)
        
    
    # Save metrics as JSON (handle NaN values)
    metrics_file = f"{output_dir}/results.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=4, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    
    return output_dir