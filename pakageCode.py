#!/usr/bin/env python
"""
gather_code.py

递归收集项目中的代码文件并合并到 all_code_snapshot.txt
"""

from pathlib import Path

# === 可自定义参数 ===
PROJECT_ROOT = Path(__file__).resolve().parent          # 项目根目录（脚本所在处）
OUTPUT_FILE  = PROJECT_ROOT / "all_code_snapshot.txt"   # 合并输出路径
CODE_EXTS    = {".py"}                                  # 需要提取的代码扩展名
EXCLUDE_DIRS = {".git", ".vscode", "__pycache__", "data", "env", "venv"}  # 排除目录

def is_code_file(path: Path) -> bool:
    return path.suffix.lower() in CODE_EXTS

def should_skip(path: Path) -> bool:
    # 判断路径是否在排除目录中
    parts = set(path.parts)
    return bool(parts & EXCLUDE_DIRS)

def gather_code(root: Path) -> None:
    with OUTPUT_FILE.open("w", encoding="utf-8") as out:
        for file in sorted(root.rglob("*")):
            if file.is_file() and is_code_file(file) and not should_skip(file):
                rel_path = file.relative_to(root)
                out.write(f"# --- {rel_path} ---\n")
                out.write(file.read_text(encoding="utf-8", errors="ignore"))
                out.write("\n\n")
    print(f"✅ 已合并代码至: {OUTPUT_FILE}")

if __name__ == "__main__":
    gather_code(PROJECT_ROOT)
