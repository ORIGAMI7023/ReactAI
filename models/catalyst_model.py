"""
Model 层：负责
1. 读取 CSV
2. 将 SMILES 转成 (Morgan 指纹 + 分子描述符) 特征
3. 训练 / 预测 XGBoost 回归模型
4. 模型持久化

⚠ 当前版本：
- 仅支持固定 4 列反应条件：Ligand, Additive, Base, Aryl halide
- 数据集需包含 "Output" 列作为产率 (label)
- 无超参搜索、无不确定度估计、无并行特征提取
"""

from __future__ import annotations

import os
import re
import joblib
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors
from concurrent.futures import ProcessPoolExecutor


DESCRIPTOR_NAMES: List[str] = [name for name, _ in Descriptors._descList]

# 全局描述符计算器（多进程无法传递实例，这里简化为全局）
_GLOBAL_DESCRIPTOR_CALC = MoleculeDescriptors.MolecularDescriptorCalculator(
    DESCRIPTOR_NAMES
)

def _row_to_features(args):
    """供多进程调用的顶级函数（避免 lambda / 局部函数不能 pickle）"""
    row, cols = args
    return _calc_row_features(row, cols, _GLOBAL_DESCRIPTOR_CALC)


def _detect_columns(df: pd.DataFrame,
                    label_hint: str = "yield") -> tuple[list[str], str]:
    """
    自动识别：
      - 标签列：列名里包含 label_hint（默认 'yield'），若无就取最后一列
      - 条件列：除标签列外的所有列
    """
    label_cols = [c for c in df.columns if label_hint in c.lower()]
    label_col = label_cols[0] if label_cols else df.columns[-1]
    feature_cols = [c for c in df.columns if c != label_col]
    return feature_cols, label_col


def _calc_features_for_smiles(smiles: str,
                              descriptor_calculator: MoleculeDescriptors
                              ) -> List[float]:
    """
    给定一个 SMILES，返回 200 位 Morgan 指纹 + 全部分子描述符
    如果 SMILES 无效，用 0 填充。
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [0] * (200 + len(DESCRIPTOR_NAMES))

    fp_bits = list(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=200)
                   .ToBitString())
    fp = [int(b) for b in fp_bits]
    descriptors = descriptor_calculator.CalcDescriptors(mol)
    return fp + list(descriptors)


def _calc_row_features(row: pd.Series,
                       cols: list[str],
                       descriptor_calculator: MoleculeDescriptors) -> list[float]:
    """给一行数据（任意列数）生成特征向量"""
    feats: list[float] = []
    for col in cols:
        feats.extend(
            _calc_features_for_smiles(str(row[col]), descriptor_calculator)
        )
    return feats


# ---------------- CatalystModel ---------------- #
class CatalystModel:
    """
    机器学习模型包装器
    """
    def __init__(self) -> None:
        # RDKit 描述符计算器
        self._descriptor_calc = MoleculeDescriptors.MolecularDescriptorCalculator(
            DESCRIPTOR_NAMES
        )

        # 初始化 XGBoostRegressor
        self.model = xgb.XGBRegressor(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            tree_method="gpu_hist",  # 若无 GPU 可改为 'auto'
            n_jobs=-1,
            objective="reg:squarederror",
        )

    # ---------- 核心接口 ---------- #
    def load_csv_and_extract(self,
                         csv_path: str,
                         smiles_columns: Optional[list[str]] = None,
                         label_column: Optional[str] = None,
                         use_multiproc: bool = False
                         ) -> tuple[np.ndarray, Optional[np.ndarray], pd.DataFrame]:
        """
        读取 CSV 并生成 (X, y, dataframe)

        参数
        ----
        csv_path       : CSV 文件路径
        smiles_columns : 指定参与特征提取的列；None = 自动识别
        label_column   : 指定标签列；None = 自动识别
        use_multiproc  : True → 使用多进程加速特征提取
        """
        df = pd.read_csv(csv_path)

        # ---------- 自动识别列 ----------
        if smiles_columns is None or label_column is None:
            smiles_columns, auto_label = _detect_columns(df)
            label_column = label_column or auto_label

        # ---------- 基本检查 ----------
        for col in smiles_columns:
            if col not in df.columns:
                raise ValueError(f"CSV 缺少列：{col}")
        if label_column not in df.columns:
            raise ValueError(f"CSV 缺少标签列：{label_column}")

        # ---------- 特征提取 ----------
        if use_multiproc and len(df) > 10:
            with ProcessPoolExecutor(max_workers=os.cpu_count()) as exe:
                features = list(exe.map(
                    _row_to_features,
                    [(row, smiles_columns) for _, row in df.iterrows()]
                ))
        else:
            features = [
                _calc_row_features(row, smiles_columns, _GLOBAL_DESCRIPTOR_CALC)
                for _, row in df.iterrows()
            ]

        X = np.asarray(features, dtype=np.float32)
        y = df[label_column].values.astype(np.float32) if label_column else None
        return X, y, df

    def train_model(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        训练模型；这里直接 fit 全量数据
        """
        if y is None:
            raise ValueError("训练时 y 不能为空")
        self.model.fit(X, y, verbose=False)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        批量预测
        """
        return self.model.predict(X)

    # ---------- 持久化 ---------- #
    def save_model(self, path: os.PathLike) -> None:
        joblib.dump(self.model, path)

    def load_model(self, path: os.PathLike) -> None:
        if not Path(path).exists():
            raise FileNotFoundError(path)
        self.model = joblib.load(path)
