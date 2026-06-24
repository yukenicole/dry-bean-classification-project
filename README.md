# 基于Dry Bean Dataset的全流程机器学习项目

## 1. 项目简介

本项目是一个完整的机器学习工程实践，旨在基于Dry Bean Dataset（干豆数据集）完成一个从数据分析、数据处理、多算法实验到最终工程化集成的全流程项目。项目严格按照课程要求，实现了数据探索、清洗、多种分类算法的训练与多维度对比分析，并最终封装成一个可通过命令行调用的应用程序。

## 2. 项目架构

为了实现代码的模块化和可维护性，项目采用以下文件夹架构：

```
.
├── data/                # 存放原始数据集文件
│   ├── Dry_Bean_Dataset_Dirty_train.csv
│   ├── Dry_Bean_Dataset_Dirty_test.csv
│   └── Dry_Bean_Dataset_Dirty_val.csv
├── notebooks/           # 存放探索性数据分析的Jupyter Notebook
│   └── 01-data-analysis.ipynb
├── src/                 # 存放项目核心源代码
│   ├── data_preprocessing.py  # 数据预处理模块
│   └── main.py                # 项目主程序
├── results/             # (可选) 存放实验结果图表
├── .gitignore           # 定义Git忽略规则
├── requirements.txt     # 项目依赖库列表
└── README.md            # 项目说明文档
```

## 3. 数据分析与处理

### 3.1 数据分析

通过对原始 `Dirty` 数据集的探索性数据分析（EDA），我们发现了以下主要的数据污染问题：

*   **缺失值**: `Perimeter`, `Solidity`, `Compactness` 等特征列存在数据缺失。
*   **错误数据类型**: `Solidity` 和 `Compactness` 列因包含非数值型字符串（如'nan'）而被错误地识别为文本类型。
*   **标签不一致**: 目标列 `Class` 中存在多种不一致的写法，如大小写混合 (`DERMASON` vs `dermason`)、拼写错误 (`s3ker`, `h0r0z`) 等。

### 3.2 数据处理

针对以上问题，我们制定并实施了以下数据清洗和预处理策略：

1.  **修复错误类型**: 将 `Solidity` 和 `Compactness` 列中的非数值字符串替换为 `NaN`，然后将整列转换为浮点数类型。
2.  **填充缺失值**: 对所有存在缺失值的数值特征列，采用**中位数填充**策略，以增强对异常值的鲁棒性。
3.  **清洗并统一标签**: 对 `Class` 列进行了一系列字符串操作，包括全部转为小写、去除前后空格、修正所有已知的拼写错误，最终将所有标签统一为7个干净的类别。
4.  **特征缩放**: 在模型训练前，对所有数值型特征使用 `StandardScaler` 进行标准化，以消除量纲差异，确保所有特征在同等尺度上参与模型训练。
5.  **标签编码**: 使用 `LabelEncoder` 将文本类型的类别标签转换为模型可以理解的数字。

## 4. 实现的算法

本项目实现了以下四种业界常用且具有代表性的多分类算法：

1.  **逻辑回归 (Logistic Regression)**: 一个经典、高效的线性分类模型，作为性能基准。
2.  **随机森林 (Random Forest)**: 一种强大的基于决策树的集成学习模型。
3.  **支持向量机 (SVM)**: 一种基于最大间隔思想的强大分类器，在处理非线性问题上表现优异。
4.  **XGBoost**: 一种梯度提升决策树的高性能实现，被誉为“竞赛夺冠神器”。

## 5. 如何运行

请按照以下步骤来设置环境并运行本项目：

**第一步：克隆或下载项目**

将本项目代码下载到你的本地机器。

**第二步：创建并激活虚拟环境**

在项目根目录下，打开命令行工具，执行以下指令：

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境 (Windows)
.\venv\Scripts\activate

# 如果在PowerShell中遇到权限问题，请先运行此命令
# Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

**第三步：安装依赖库**

在虚拟环境激活的状态下，执行：

```bash
pip install -r requirements.txt
```

**第四步：运行主程序**

通过命令行进入 `src` 目录，然后通过 `--model` 参数指定你想要运行的模型。

```bash
cd src

# 示例：训练并评估支持向量机 (SVM) 模型
python main.py --model svm

# 示例：训练并评估 XGBoost 模型
python main.py --model xgboost
```

支持的模型选项包括: `logistic_regression`, `random_forest`, `svm`, `xgboost`。

## 6. 实验结果

以下表格汇总了所有四种模型在**测试集**上的最终准确率。

| 算法 (Algorithm) | 测试集准确率 (Test Accuracy) |
| :--- | :--- |
| **支持向量机 (SVM)** | **0.9288** |
| XGBoost | 0.9236 |
| 随机森林 (Random Forest) | 0.9214 |
| 逻辑回归 (Logistic Regression) | 0.9185 |

从结果可以看出，在本次实验中，**支持向量机 (SVM)** 在测试集上取得了最高的准确率，表现最佳。
