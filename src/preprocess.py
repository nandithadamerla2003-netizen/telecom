import pandas as pd

def preprocess_data(path):
    df = pd.read_csv("data/Telecom Customer Churn.csv")

    # Handle missing values
    df.dropna(inplace=True)
    # Encode target variable
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Convert categorical variables
    df = pd.get_dummies(df, drop_first=True)

    return df