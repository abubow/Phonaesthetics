import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt

def read_dataset():
    """
    Reads the dataset from a CSV file and returns a pandas DataFrame.
    """
    df = pd.read_csv('SpotifyFeatures.csv')
    return df

def display_basic_info(df):
    """
    Displays basic information about the DataFrame.
    """
    print("First 5 rows of the dataset:")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nStatistical Summary:")
    print(df.describe())

if __name__ == "__main__":
    df = read_dataset()
    display_basic_info(df)