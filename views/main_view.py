import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from viewmodels.main_viewmodel import MainViewModel


class MainView(tk.Tk):
    """MVVM - View 层：仅负责界面呈现与事件响应"""

    def __init__(self):
        super().__init__()
        self.title("ReactAI - Reaction Yield Predictor")
        self.geometry("800x500")

        # 绑定 ViewModel
        self.vm = MainViewModel()

        # ====== 1. 顶部按钮区 ======
        btn_frame = ttk.Frame(self, padding=10) 
        btn_frame.pack(fill=tk.X)

        # 是否启用多进程按钮
        self.use_mp_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(btn_frame, text="多进程加速",
                        variable=self.use_mp_var).grid(
            row=0, column=3, padx=5)
        # 默认启用
        self.use_mp_var.set(True)                

        self.train_path_var = tk.StringVar()
        self.pred_path_var = tk.StringVar()

        ttk.Button(btn_frame, text="选择训练 CSV",
                   command=self._choose_train_file).grid(row=0, column=0, padx=5)
        ttk.Entry(btn_frame, textvariable=self.train_path_var,
                  width=45, state="readonly").grid(row=0, column=1, padx=5)

        ttk.Button(btn_frame, text="开始训练",
                   command=self._start_training).grid(row=0, column=2, padx=5)

        ttk.Button(btn_frame, text="选择预测 CSV",
                   command=self._choose_pred_file).grid(row=1, column=0, padx=5, pady=3)
        ttk.Entry(btn_frame, textvariable=self.pred_path_var,
                  width=45, state="readonly").grid(row=1, column=1, padx=5)
        ttk.Button(btn_frame, text="开始预测",
                   command=self._start_prediction).grid(row=1, column=2, padx=5)

        # ====== 2. 状态显示 ======
        self.status_var = tk.StringVar(value="欢迎使用 ReactAI")
        ttk.Label(self, textvariable=self.status_var,
                  foreground="blue").pack(anchor="w", padx=12, pady=4)

        # ====== 3. 结果表格区 ======
        self.tree = ttk.Treeview(self, columns=("idx", "pred"), show="headings")
        self.tree.heading("idx", text="Index")
        self.tree.heading("pred", text="Predicted Yield")
        self.tree.column("idx", width=80, anchor="center")
        self.tree.column("pred", width=120, anchor="center")
        self.tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    # ---------- 事件处理 ---------- #
    def _choose_train_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if path:
            self.train_path_var.set(path)

    def _choose_pred_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if path:
            self.pred_path_var.set(path)

    def _start_training(self):
        path = self.train_path_var.get()
        if not path:
            messagebox.showwarning("提示", "请先选择训练 CSV 文件")
            return
        try:
            self.status_var.set("正在训练，请稍候…")
            self.update_idletasks()

            # 调用 ViewModel
            self.vm.train_from_csv(path, self.use_mp_var.get())

            self.status_var.set("训练完成！模型已保存")
            messagebox.showinfo("完成", "模型训练完成")
        except Exception as e:
            self.status_var.set("训练失败")
            messagebox.showerror("错误", str(e))

    def _start_prediction(self):
        path = self.pred_path_var.get()
        if not path:
            messagebox.showwarning("提示", "请先选择预测 CSV 文件")
            return
        try:
            self.status_var.set("预测中…")
            self.update_idletasks()

            preds = self.vm.predict_from_csv(path)

            # 显示结果
            for i in self.tree.get_children():
                self.tree.delete(i)
            for idx, y in enumerate(preds):
                self.tree.insert("", "end", values=(idx, f"{y:.2f}%"))

            self.status_var.set(f"预测完成，共 {len(preds)} 条")
        except Exception as e:
            self.status_var.set("预测失败")
            messagebox.showerror("错误", str(e))


# 仅供独立运行测试
if __name__ == "__main__":
    app = MainView()
    app.mainloop()
