"""
Data cleaning functions for the shot quality project.

This script will prepare a new dataset for model usage.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from app.modelcalcs.helpers.data_helpers import calculate_speed_from_distance_and_time, extract_player_coords, calculate_angle_from_basket

def read_parquet(file_path):
    """
    Reads a Parquet file and returns a pandas DataFrame.

    Parameters:
    file_path (str): The path to the Parquet file.

    Returns:
    pd.DataFrame: The loaded DataFrame.
    """
    return pd.read_parquet(file_path)


def explore_file(file_path):
    """
    Explores a Parquet file by printing its shape, columns, and first few rows.

    Parameters:
    file_path (str): The path to the Parquet file.
    """
    df = read_parquet(file_path)
    print(f"Shape of the DataFrame: {df.shape}")
    print(f"Columns in the DataFrame: {df.columns.tolist()}")
    print("First few rows of the DataFrame:")
    print(df.head())
    df.head(10).to_csv("app/modelcalcs/data/initial/shot_events.csv", index=False)


def check_tracking_cleanliness():
    """
    Checks the cleanliness of tracking data in the DataFrame.

    Parameters:
    df (pd.DataFrame): The DataFrame to check.

    Returns:
    dict: A dictionary containing cleanliness metrics.
    """
    df = read_parquet("app/modelcalcs/data/initial/tracking_frames.parquet")

    #number of unique shots
    unique_shots = df['ShotId'].nunique()

    #number of rows with RelativeTimeSeconds = 0
    zero_relative_time = df[df['RelativeTimeSeconds'] == 0].shape[0]

    #number of rows with SecondsToRelease = 0
    zero_seconds_to_release = df[df['SecondsToRelease'] == 0].shape[0]

    print(f"Number of unique shots: {unique_shots}")
    print(f"Number of rows with RelativeTimeSeconds = 0: {zero_relative_time}")
    print(f"Number of rows with SecondsToRelease = 0: {zero_seconds_to_release}")

    cleanliness_report = {
        "unique_shots": unique_shots,
        "zero_relative_time": zero_relative_time,
        "zero_seconds_to_release": zero_seconds_to_release
    }

    return cleanliness_report


def check_lineup_cleanliness():
    """
    Checks the cleanliness of line-up data in the DataFrame.

    Parameters:
    df (pd.DataFrame): The DataFrame to check.

    Returns:
    dict: A dictionary containing cleanliness metrics.
    """
    df = read_parquet("app/modelcalcs/data/initial/shot_lineups.parquet")

    #number of unique shots
    unique_shots = df['ShotId'].nunique()

    #number of rows with shooter role
    shooter_role_count = df[df['Role'] == "shooter"].shape[0]

    #number of rows with primary defender role
    primary_defender_role_count = df[df['Role'] == "primary_defender"].shape[0]

    #number of rows with teammate role
    teammate_role_count = df[df['Role'] == "teammate"].shape[0]

    #number of rows with defender role
    defender_role_count = df[df['Role'] == "defender"].shape[0]

    print(f"Number of unique shots: {unique_shots}")
    print(f"Number of rows with shooter role: {shooter_role_count}")
    print(f"Number of rows with primary defender role: {primary_defender_role_count}")
    print(f"Number of rows with teammate role: {teammate_role_count}")
    print(f"Number of rows with defender role: {defender_role_count}")

    cleanliness_report = {
        "unique_shots": unique_shots,
        "shooter_role_count": shooter_role_count,
        "primary_defender_role_count": primary_defender_role_count,
        "teammate_role_count": teammate_role_count,
        "defender_role_count": defender_role_count
    }

    return cleanliness_report


def check_shooter_val_counts():
    """
    Checks the value counts of the 'Shooter' column in the DataFrame.

    Returns:
    pd.Series: A series containing the value counts of the 'Shooter' column.
    """
    df = read_parquet("app/modelcalcs/data/initial/shot_events.parquet")
    shooter_val_counts = df['ShooterId'].value_counts()
    print(shooter_val_counts)

    #show histogram of the value counts
    shooter_val_counts.hist()
    plt.show()
    return shooter_val_counts


def grenade_checker(shot_events_df, last_frame_tracking_df):
    model_df = pd.merge(shot_events_df, last_frame_tracking_df[['ShotId', 'ShotClockSeconds']], on='ShotId', how='inner')
    model_df['Grenade'] = model_df['ShotClockSeconds'] < 3
    model_df.drop(columns=['ShotClockSeconds'], inplace=True)
    return model_df


def player_locations(model_df, shot_lineups_df, first_frame_tracking_df, last_frame_tracking_df, role="shooter"):
    # Identify the shooter and primary defender ids
    player_ids = shot_lineups_df[shot_lineups_df['Role'] == role][['ShotId', 'PlayerId', 'Slot']].rename(columns={'PlayerId': f'{role.capitalize()}Id', 'Slot': f'{role.capitalize()}Slot'})

    # Add shooter positions at first and last frame
    player_first = player_ids.copy()
    player_first[[f'{role.capitalize()}FirstX', f'{role.capitalize()}FirstY']] = player_first.apply(
        lambda row: extract_player_coords(row, role, first_frame_tracking_df), 
        axis=1
    )
    
    player_last = player_ids.copy()
    player_last[[f'{role.capitalize()}LastX', f'{role.capitalize()}LastY']] = player_last.apply(
        lambda row: extract_player_coords(row, role, last_frame_tracking_df), 
        axis=1
    )

    # Merge shooter tracking data into model_df
    model_df = model_df.merge(
        player_first[['ShotId', f'{role.capitalize()}FirstX', f'{role.capitalize()}FirstY']], 
        on='ShotId', 
        how='left'
    )
    model_df = model_df.merge(
        player_last[['ShotId', f'{role.capitalize()}LastX', f'{role.capitalize()}LastY']], 
        on='ShotId', 
        how='left'
    )
    return model_df


def prep_model_df(folder):
    """
    Prepares the model DataFrame by merging shot events and lineups data.

    Returns:
    pd.DataFrame: The prepared model DataFrame.
    """
    # Step 1: Read shot events data and lineup data
    shot_events_df = read_parquet(f"app/modelcalcs/data/{folder}/shot_events.parquet")
    shot_lineups_df = read_parquet(f"app/modelcalcs/data/{folder}/shot_lineups.parquet")
    shot_tracking_df = read_parquet(f"app/modelcalcs/data/{folder}/tracking_frames.parquet")

    last_frame_tracking_df = shot_tracking_df[shot_tracking_df['SecondsToRelease'] == 0]
    first_frame_tracking_df = shot_tracking_df[shot_tracking_df['RelativeTimeSeconds'] == 0]


    # Step 2: For each shot event, determine if the shot is a grenade (i.e., a shot with less than 3 seconds on the shot clock)
    model_df = grenade_checker(shot_events_df, last_frame_tracking_df)

    # Step 3: Shooter and Primary Defender Locations (first and last frame)
    model_df = player_locations(model_df, shot_lineups_df, first_frame_tracking_df, last_frame_tracking_df, role="shooter")
    model_df = player_locations(model_df, shot_lineups_df, first_frame_tracking_df, last_frame_tracking_df, role="primary_defender")

    # Step 4: Shot Distance and Angle
    model_df['ShotDistance'] = np.sqrt((88.75 - model_df['ShooterLastX'])**2 + (25 - model_df['ShooterLastY'])**2)
    model_df['ShotAngle'] = model_df.apply(lambda row: calculate_angle_from_basket((row['ShooterLastX'], row['ShooterLastY'])), axis=1)

    # Step 5: Player speeds
    model_df['ShooterSpeed'] = model_df.apply(lambda row: calculate_speed_from_distance_and_time(
        (row['ShooterFirstX'], row['ShooterFirstY']),
        (row['ShooterLastX'], row['ShooterLastY']),
        frames=row['FrameCount'], hz=50
    ), axis=1)

    model_df['PrimaryDefenderSpeed'] = model_df.apply(lambda row: calculate_speed_from_distance_and_time(
        (row['Primary_defenderFirstX'], row['Primary_defenderFirstY']),
        (row['Primary_defenderLastX'], row['Primary_defenderLastY']),
        frames=row['FrameCount'], hz=50
    ), axis=1)

    # Step 6: Defender distance to shooter
    model_df['DefenderDistanceToShooter'] = np.sqrt((model_df['Primary_defenderLastX'] - model_df['ShooterLastX'])**2 + (model_df['Primary_defenderLastY'] - model_df['ShooterLastY'])**2)

    #TODO:
    # Step 7: Shooter movement angle
    # Step 8: Primary defender closeout angle

    # Step 9: Drop unnecessary columns and save the final model DataFrame to a CSV file
    columns_to_keep = [
        'ShotId',
        'DataSplit',
        'ShotValue',
        'ShotMade',
        'PointsScored',
        'Grenade',
        'ShotDistance',
        'ShotAngle',
        'ShooterSpeed',
        'PrimaryDefenderSpeed',
        'DefenderDistanceToShooter',
    ]

    model_df = model_df[columns_to_keep]

    model_df.to_csv(f"app/modelcalcs/data/{folder}/transformed/model_df.csv", index=False)
    return model_df

if __name__ == "__main__":
    prep_model_df()