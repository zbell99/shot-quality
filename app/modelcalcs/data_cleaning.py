"""
Data cleaning functions for the shot quality project.

This script will prepare a new dataset for model usage.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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

if __name__ == "__main__":
    check_shooter_val_counts()