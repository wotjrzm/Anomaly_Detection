import pandas as pd
from sklearn.datasets import fetch_openml

def load_fraud(data_home='./data'):
    """
    OpenML의 Credit Card Fraud 데이터셋(data_id=42175)을 불러옵니다.
    첫 실행 시 data_home에 내려받아 캐시합니다.

    - Time 컬럼은 제거합니다.
    - Amount 스케일링은 데이터 누수를 막기 위해 분할 이후 Train으로만 fit 합니다
      (dataset.get_splits 참고).
    """
    print("Loading Credit Card Fraud dataset (OpenML 42175)...")
    df = fetch_openml(data_id=42175, as_frame=True, parser='auto', data_home=data_home).frame
    df = df.drop(columns=['Time'])
    df['Amount'] = df['Amount'].astype(float)
    df['Class'] = pd.to_numeric(df['Class'].astype(str)).astype(int)
    print(f"Success! Shape: {df.shape}. Fraud Ratio: {df['Class'].mean():.4f}")
    return df
