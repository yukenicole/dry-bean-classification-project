import pandas as pd
import numpy as np

def clean_and_preprocess(df):
    """清洗并预处理Dry Bean数据集的DataFrame。"""
    cleaned_df = df.copy()
    
    # 1. 清洗特征列
    if 'Solidity' in cleaned_df.columns:
        cleaned_df['Solidity'] = pd.to_numeric(cleaned_df['Solidity'].replace('nan', np.nan), errors='coerce')
    if 'Compactness' in cleaned_df.columns:
        cleaned_df['Compactness'] = pd.to_numeric(cleaned_df['Compactness'], errors='coerce')
    
    # 2. 清洗目标列
    if 'Class' in cleaned_df.columns:
        cleaned_df['Class'] = (cleaned_df['Class'].str.lower()
                                         .str.strip()
                                         .str.replace('s3ker', 'seker')
                                         .str.replace('h0r0z', 'horoz')
                                         .str.replace('d3rmason', 'dermason')
                                         .str.replace('b0mbay', 'bombay')
                                         .str.replace('s3k3r', 'seker')
                                         .str.replace('d3rmas0n', 'dermason'))
    
    # 3. 填充缺失值
    # 注意：在真实的项目中，这里应该使用在训练集上计算好的中位数来填充验证集和测试集
    # 为了简化，我们暂时让每个数据集使用自己的中位数
    for col in ['Perimeter', 'Solidity', 'Compactness']:
        if col in cleaned_df.columns and cleaned_df[col].isnull().any():
            median_val = cleaned_df[col].median()
            cleaned_df[col] = cleaned_df[col].fillna(median_val)
            
    return cleaned_df
