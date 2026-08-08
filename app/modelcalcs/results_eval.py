import pandas as pd

"""
Results evaluation functions for the shot quality project.

This script will use the selected model results to assess shooter-specific skill via model residuals and build a leaderboard of shooting talent for players in the holdout set.
"""

def shooter_skill(folder):
    """
    For each shooter in the training/test set, calculate the residuals of their shots based on (ShotMake-ExpectedShotMake)*ShotValue
    """

    shot_events = pd.read_parquet(f"app/modelcalcs/data/{folder}/shot_events.parquet")
    training_probabilites = pd.read_csv(f"app/modelcalcs/results/{folder}/logistic_regression_train_val_probabilities.csv")
    test_probabilites = pd.read_csv(f"app/modelcalcs/results/{folder}/logistic_regression_test_predictions.csv")

    df = shot_events.merge(training_probabilites, on="ShotId", how="inner")
    test_df = shot_events.merge(test_probabilites, on="ShotId", how="inner")

    player_residual_dict = {}
    for player in df['ShooterId'].unique():
        player_df = df[df['ShooterId'] == player]
        player_df['Residual'] = player_df['ShotMade'] - player_df['shot_quality_probability']
        player_skill = player_df['Residual'].mean()  # Average residual per shot

        if len(player_df) < 30: #sample size too small, weight the residuals down to avoid overfitting
            player_skill = player_skill * (len(player_df) / 30)
            print(f"ShooterId: {player}, Residual Skill: {player_skill} (Insufficient data, only {len(player_df)} shots)")
        
        player_residual_dict[player] = player_skill

    df['shot_make_probability'] = df['shot_quality_probability'] + df['ShooterId'].map(player_residual_dict)
    df['shot_make_probability'] = df['shot_make_probability'].clip(0, 1)
    df['shooter_pts_added'] = (df['shot_make_probability'] - df['shot_quality_probability']) * df['ShotValue']

    shooter_leaderboard = df.groupby('ShooterId').agg(
        TotalShots=('ShotId', 'count'),
        shooter_skill_estimate=('shooter_pts_added', 'mean')
    ).reset_index()

    # Filter the leaderboard to only include shooters present in the test set
    shooter_leaderboard = shooter_leaderboard[shooter_leaderboard['ShooterId'].isin(test_df['ShooterId'].unique())]

    for player in test_df['ShooterId'].unique():
        if player not in player_residual_dict:
            shooter_leaderboard = pd.concat([
                shooter_leaderboard,
                pd.DataFrame([{
                    'ShooterId': player,
                    'TotalShots': 0,
                    'shooter_skill_estimate': 0.0
                }])
            ], ignore_index=True)
    
    shooter_leaderboard['Rank'] = shooter_leaderboard['shooter_skill_estimate'].rank(ascending=False, method='min')
    shooter_leaderboard = shooter_leaderboard.sort_values(by='Rank', ascending=True).reset_index(drop=True)

    shooter_leaderboard.to_csv(f"app/modelcalcs/results/{folder}/shooter_leaderboard.csv", index=False)

    test_df['shot_make_probability'] = test_df['shot_quality_probability'] + test_df['ShooterId'].map(player_residual_dict)
    test_df['shot_make_probability'] = test_df['shot_make_probability'].clip(0, 1)
    test_df['shot_make_probability'] = test_df['shot_make_probability'].fillna(test_df['shot_quality_probability'])  # Fill NaN values with shot_quality_probability for shooters not in training set



    test_df = test_df[['ShotId', 'ShooterId', 'shot_quality_probability', 'shot_make_probability']]
    test_df.to_csv(f"app/modelcalcs/results/{folder}/predictions.csv", index=False)

    # Convert DataFrame to JSON-serializable format (convert numpy types to native Python types)
    return shooter_leaderboard.astype({
        'TotalShots': int,
        'shooter_skill_estimate': float,
        'Rank': int
    }).to_dict('records')