# import os
# import sys

# # ==== 强制手动加载 xgboost.dll ====
# try:
#     import xgboost
#     dll_path = os.path.abspath(os.path.join(
#         os.path.dirname(__file__), "xgboost", "lib", "xgboost.dll"
#     ))
#     if os.path.exists(dll_path):
#         os.environ["PATH"] = f"{os.path.dirname(dll_path)};{os.environ['PATH']}"
#         xgboost._load_lib(dll_path)
#     else:
#         print("警告：未找到 xgboost.dll，程序可能无法正常运行")
# except Exception as e:
#     print(f"加载 xgboost.dll 失败: {e}")

import views.main_view as main_view

if __name__ == "__main__":
    app = main_view.MainView()
    app.mainloop()
