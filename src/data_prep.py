"""Shared data loading and preprocessing for the credit fairness project."""
import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_prepare(csv_path='../data/german_credit.csv', test_size=0.25, random_state=42):
    """Load German Credit data, derive the sex attribute, one-hot encode features,
    and return a stratified train/test split (features exclude the sensitive attribute)."""
    df = pd.read_csv(csv_path)
    df['sex'] = df['personal_status_sex'].apply(lambda x: 'female' if 'female' in x else 'male')

    sensitive = df['sex'].copy()
    y = df['credit_risk']
    X = df.drop(columns=['credit_risk', 'sex', 'personal_status_sex'])
    X_encoded = pd.get_dummies(X, drop_first=True)

    return train_test_split(
        X_encoded, y, sensitive,
        test_size=test_size, random_state=random_state, stratify=y
    )
