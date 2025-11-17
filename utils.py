
# Utility helpers for the hospital forecasting project
import pandas as pd
from datetime import datetime

def load_and_parse(path, date_col='Admission_Date'):
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors='coerce')
    df = df.dropna(subset=[date_col])
    df['ds'] = df[date_col].dt.to_period('M').dt.to_timestamp()
    return df
