import pandas as pd

file_path = r'c:\Users\vighnesh laxman kada\Quick Hire Al Case study\Forecasting Case- Study.xlsx'
try:
    df = pd.read_excel(file_path)
    print("Columns:", df.columns.tolist())
    print("\nFirst 5 rows:\n", df.head())
    print("\nData info:")
    print(df.info())
    print("\nUnique States:", df['State'].unique() if 'State' in df.columns else "State column not found")
except Exception as e:
    print(f"Error reading excel: {e}")
