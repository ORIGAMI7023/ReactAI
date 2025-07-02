import os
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
        # 持有唯一的 Model 实例
        self.model = CatalystModel()

        # 若存在已训练模型，则直接加载
        if self.MODEL_FILE.exists():
            try:
                self.model.load_model(self.MODEL_FILE)
            except Exception:
                # 如果加载失败，可选择忽略并覆盖
                pass

    # ---------- 公共接口，供 View 调用 ---------- #
    def train_from_csv(self, csv_path: str) -> None:
        """
        读取 CSV → 特征提取 → 训练模型 → 保存模型
        """
        X, y, _ = self.model.load_csv_and_extract(
            csv_path,
            smiles_columns=self.DEFAULT_SMILES_COLS,
            label_column=self.LABEL_COL,
        )

        # 训练
        self.model.train_model(X, y)

        # 保存到磁盘，供下次直接使用
        self.model.save_model(self.MODEL_FILE)

    def predict_from_csv(self, csv_path: str) -> List[float]:
        """
        读取 CSV → 特征提取 → 加载/使用已训练模型 → 返回预测列表
        """
        # 若模型未加载，尝试载入
        if not self.model or not hasattr(self.model, "model"):
            self.model.load_model(self.MODEL_FILE)

        X, _, _ = self.model.load_csv_and_extract(
            csv_path,
            smiles_columns=self.DEFAULT_SMILES_COLS,
            label_column=None,  # 预测阶段无标签
        )

        preds = self.model.predict(X)
        return preds.tolist()
