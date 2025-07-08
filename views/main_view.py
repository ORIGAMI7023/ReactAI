import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import threading, queue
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
        
        # 预测模型选择下拉框
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(btn_frame, textvariable=self.model_var,
                                        state="readonly", width=45)
        self.model_combo.grid(row=2, column=1, padx=5, pady=3)
        self.model_combo.bind("<<ComboboxSelected>>",
                            lambda e: self._toggle_predict_btn())
        ttk.Label(btn_frame, text="选择模型").grid(row=2, column=0, padx=5)

        # 修改预测按钮：初始禁用
        self.predict_button = ttk.Button(btn_frame, text="开始预测",
                                        command=self._start_prediction,
                                        state=tk.DISABLED)
        self.predict_button.grid(row=1, column=2, padx=5)
        
        ttk.Button(btn_frame, text="加载模型文件",
           command=self._choose_model_file).grid(row=2, column=2, padx=5)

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
        
        self._refresh_model_list()
        
        self.msg_q = queue.Queue()
        self.after(100, self._poll_queue)

    # ---------- 事件处理 ---------- #
    def _choose_train_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if path:
            self.train_path_var.set(path)

    def _choose_pred_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if path:
            self.pred_path_var.set(path)
            self._toggle_predict_btn()

    def _start_training(self):
            path = self.train_path_var.get()
            if not path:
                messagebox.showwarning("提示", "请先选择训练 CSV 文件")
                return
            self.status_var.set("正在训练，请稍候…")
            self.update_idletasks()
            self.use_controls(False)# 训练期间禁用按钮
            # 在后台线程跑真正的训练逻辑
            threading.Thread(
                target=self._train_job,
                args=(path, self.use_mp_var.get()),
                daemon=True).start()
            
    def _train_job(self, csv_path: str, use_mp: bool):
        """后台线程：耗时训练 → 把结果写入队列"""
        try:
            model_path = self.vm.train_from_csv(csv_path, use_multiproc=use_mp)
            self.msg_q.put(("OK", model_path))
        except Exception as e:
            self.msg_q.put(("ERR", str(e)))

    def _poll_queue(self):
        """主线程：定时检查后台消息"""
        try:
            flag, payload = self.msg_q.get_nowait()
        except queue.Empty:
            pass
        else:
            if flag == "OK":
                self._refresh_model_list(select_path=payload)
                self.status_var.set("训练完成！模型已保存")
                messagebox.showinfo("完成", "模型训练完成")
            else:
                self.status_var.set("训练失败")
                messagebox.showerror("错误", payload)
            self.use_controls(True)          # 恢复按钮可用
        finally:
            self.after(100, self._poll_queue)  # 继续定时轮询

    def _start_prediction(self):
        csv_path = self.pred_path_var.get()
        model_path = self.model_var.get()      # << 从下拉框取得选中模型
        if not csv_path:
            messagebox.showwarning("提示", "请先选择预测 CSV 文件")
            return
        if not model_path:
            messagebox.showwarning("提示", "请先选择要使用的模型")
            return
        try:
            self.status_var.set("预测中…")
            self.update_idletasks()

            # ③ 传入显式 model_path
            preds = self.vm.predict_from_csv(csv_path, model_path)

            # 显示结果
            self.tree.delete(*self.tree.get_children())
            for idx, y in enumerate(preds):
                self.tree.insert("", "end", values=(idx, f"{y:.2f}%"))

            self.status_var.set(f"预测完成，共 {len(preds)} 条")
        except Exception as e:
            self.status_var.set("预测失败")
            messagebox.showerror("错误", str(e))

    def _refresh_model_list(self, select_path: str | None = None):
        models = self.vm.list_models()
        self.model_combo["values"] = models
        if select_path:
            self.model_var.set(select_path)
        self._toggle_predict_btn()

    def _toggle_predict_btn(self):
        enable = bool(self.model_var.get()) and bool(self.pred_path_var.get())
        self.predict_button.config(state=tk.NORMAL if enable else tk.DISABLED)

    def _choose_model_file(self):
        path = filedialog.askopenfilename(
            title="选择已训练模型文件",
            filetypes=[("Model files", "*.pkl"), ("All files", "*.*")]
        )
        if not path:
            return

        # 若路径未在列表，插入到 ViewModel 的缓存并刷新下拉框
        if path not in self.vm.list_models():
            self.vm.list_models().append(path)          # 直接更新缓存
            self.model_combo["values"] = self.vm.list_models()

        # 选中新模型，并刷新按钮状态
        self.model_var.set(path)
        self._toggle_predict_btn()
        
    def use_controls(self, enable: bool):
        """统一开启 / 关闭 顶部按钮"""
        state = tk.NORMAL if enable else tk.DISABLED
        for child in self.children.values():
            if isinstance(child, ttk.Frame):
                for widget in child.winfo_children():
                    if isinstance(widget, ttk.Button):
                        widget.configure(state=state)