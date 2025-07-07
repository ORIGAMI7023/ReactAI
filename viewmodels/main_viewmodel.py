import os
import numpy as np
from pathlib import Path
from typing import List

from models.catalyst_model import CatalystModel

class MainViewModel:
    """
    MVVM - ViewModel 层：
    负责调度 Model，并把结果提供给 View。
    不做任何重的计算和数据处理。
    """

    # 默认 CSV 列名，可根据需要修改或暴露成配置
    DEFAULT_SMILES_COLS = ["Ligand", "Additive", "Base", "Aryl halide"]
    LABEL_COL = "Output"

    # 模型文件保存路径
    MODEL_FILE = Path(__file__).resolve().parent.parent / "reactai_model.pkl"

    def __init__(self) -> None:
        self.model = CatalystModel()
        self._model_paths: list[str] = [] # 缓存可用模型列表

    # ---------- 公共接口，供 View 调用 ---------- #
    
    # ---------- 训练 ----------
    def train_from_csv(self, csv_path: str, use_multiproc: bool = False) -> str:
        """训练并保存模型；返回保存路径"""
        X, y, _ = self.model.load_csv_and_extract(csv_path,
                                                  use_multiproc=use_multiproc)
        self.model.train_model(X, y)

        csv_path = Path(csv_path)
        model_path = csv_path.with_suffix("").with_name(
            csv_path.stem + "_model.pkl")
        self.model.save_model(model_path)

        if str(model_path) not in self._model_paths:
            self._model_paths.append(str(model_path))
        return str(model_path)

    # ---------- 预测 ----------
    def predict_from_csv(self, csv_path: str, model_path: str) -> list[float]:
        self.model.load_model(model_path)
        X, _, _ = self.model.load_csv_and_extract(csv_path, label_column=None)
        preds = self.model.predict(X)
        return preds.tolist()

    # ---------- 模型列表 ----------
    def list_models(self) -> list[str]:
        return self._model_paths
