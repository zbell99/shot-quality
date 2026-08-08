"""
Model training functions for the shot quality project.

This script will train models and record their output metrics to select the best candidates.
"""
import os

from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split

from app.modelcalcs.helpers.model_helpers import build_lr_candidates, build_xgb_candidates, export_results

FEATURE_COMBOS = [
    ['Grenade','ShotDistance','ShotAngle','ShooterSpeed','PrimaryDefenderSpeed','DefenderDistanceToShooter'],
]


def train_models(model_df, output_dir):
    """
    Trains models based on the provided DataFrame containing model configurations.

    Parameters:
    model_df (pd.DataFrame): A DataFrame containing model configurations, including features and hyperparameters.

    Returns:
    pd.DataFrame: A DataFrame containing the results of the trained models, including validation and test accuracies.
    """
    test_df = model_df[model_df['DataSplit'] == 'holdout']
    train_df = model_df[model_df['DataSplit'] == 'training']

    train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42)
    target = "ShotMade"

    lr_candidates, lr_best = build_lr_candidates(FEATURE_COMBOS, target, train_df, val_df, test_df, random_state=42)
    xgb_candidates, xgb_best = build_xgb_candidates(FEATURE_COMBOS, target, train_df, val_df, test_df, random_state=42)

    all_candidates = {
        'Logistic Regression': lr_candidates,
        'XGBoost': xgb_candidates
    }

    # Setup output
    os.makedirs(output_dir, exist_ok=True)

    for model_name, candidates in all_candidates.items():
        df_candidates = pd.DataFrame(candidates)
        csv_file = f"{output_dir}/{model_name.lower().replace(' ', '_')}_candidates.csv"
        df_candidates.to_csv(csv_file, index=False)
        print(f"Saved {len(candidates)} {model_name} candidates to: {csv_file}")
    
    # Export best models with visualizations
    print("\n" + "=" * 80)
    best_models = {
        'Logistic Regression': lr_best,
        'XGBoost': xgb_best
    }
    
    # Build results dict with all three best models
    results = {
        'Target': target,
    }
    
    for model_name, best in best_models.items():
        if best['results']:
            features, model_results = best['results']
            # Add features to model results
            model_results['Features'] = features
            results[model_name] = model_results
            print(f"{model_name}: {features} (Val Acc: {best['score']:.4f})")
            
        else:
            print(f"No results found for {model_name}")
    
    # Export all best models once
    try:
        export_results(results, output_dir, generate_visualizations=True)
    except Exception as e:
        print(f"ERROR exporting results: {e}")
    
    print(f"\nResults saved to: {output_dir}")

    # Return only JSON-serializable data (exclude model objects and arrays)
    response = {
        'Target': target,
        'Status': 'success',
        'Output Directory': output_dir,
    }
    
    for model_name in ['Logistic Regression', 'XGBoost']:
        if model_name in results:
            model_results = results[model_name]
            response[model_name] = {
                'Features': model_results.get('Features'),
                'Validation Accuracy': float(model_results.get('Validation Accuracy', 0)),
                'Validation Classification Report': model_results.get('Validation Classification Report'),
            }
    
    return response