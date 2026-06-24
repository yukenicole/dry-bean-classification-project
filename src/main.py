import argparse
import pandas as pd
from data_preprocessing import clean_and_preprocess
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# 导入所有模型
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb

def main():
    """主函数，用于训练和评估模型。"""
    # 1. 设置命令行参数解析
    parser = argparse.ArgumentParser(description='机器学习模型训练与评估脚本')
    parser.add_argument('--model', type=str, required=True, 
                        choices=['logistic_regression', 'random_forest', 'svm', 'xgboost'],
                        help='选择要训练和评估的模型')
    args = parser.parse_args()

    print(f"选择的模型: {args.model}")
    print("="*50)

    # 2. 加载并预处理数据
    print("加载并预处理数据...")
    try:
        train_df = pd.read_csv('../data/Dry_Bean_Dataset_Dirty_train.csv')
        test_df = pd.read_csv('../data/Dry_Bean_Dataset_Dirty_test.csv')
    except FileNotFoundError as e:
        print(f"错误: 数据文件未找到。请确保 data 文件夹在项目的根目录。 {e}")
        return

    train_df_cleaned = clean_and_preprocess(train_df)
    test_df_cleaned = clean_and_preprocess(test_df)
    print("数据加载和预处理完成！")
    print("="*50)

    # 3. 准备特征和目标
    print("准备特征和目标...")
    X_train = train_df_cleaned.drop('Class', axis=1)
    y_train = train_df_cleaned['Class']
    X_test = test_df_cleaned.drop('Class', axis=1)
    y_test = test_df_cleaned['Class']

    # 标签编码
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    # 特征缩放
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("特征和目标准备完毕！")
    print("="*50)

    # 4. 模型选择与训练
    print(f"开始训练 {args.model} 模型...")
    models = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'svm': SVC(C=1, kernel='rbf', random_state=42),
        'xgboost': xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    }
    model = models[args.model]
    model.fit(X_train_scaled, y_train_encoded)
    print("模型训练完成！")
    print("="*50)

    # 5. 评估模型
    print("在测试集上评估模型...")
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test_encoded, y_pred)
    report = classification_report(y_test_encoded, y_pred, target_names=label_encoder.classes_)

    print(f"--- {args.model} 在测试集上的最终表现 ---")
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print("\n分类报告 (Classification Report):")
    print(report)

if __name__ == '__main__':
    main()
