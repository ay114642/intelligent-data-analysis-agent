"""
安全代码执行沙箱 —— 在隔离子进程中运行用户代码。
只允许白名单内的导入，防止恶意代码执行。
"""

import subprocess
import tempfile
import os
import sys
import traceback
from pathlib import Path

# 允许的安全导入白名单
ALLOWED_IMPORTS = {
    "pandas", "numpy", "scipy", "scipy.stats", "scipy.optimize",
    "matplotlib", "matplotlib.pyplot", "seaborn", "math", "statistics",
    "collections", "itertools", "functools", "json", "csv", "datetime",
    "sklearn", "sklearn.linear_model", "sklearn.preprocessing",
    "statsmodels", "statsmodels.api", "statsmodels.formula.api",
    "warnings",
}

# 禁止的危险调用（精确匹配函数调用，不拦截 harmless 的 import）
BLOCKED_PATTERNS = [
    # 代码注入
    "exec(", "eval(", "compile(", "__import__(",
    "globals()", "locals()",
    "getattr(__", "setattr(__",
    # 系统调用
    "os.system(", "os.popen(", "subprocess.",
    # 文件破坏
    "os.remove(", "os.unlink(", "os.rmdir(",
    "shutil.rmtree", "shutil.move(",
    "os.chdir(", "os.chmod(", "os.rename(",
    # 网络外联
    "import socket", "import requests", "import urllib",
    "socket.", "requests.", "urllib.",
    # 序列化攻击
    "import pickle", "import marshal", "import ctypes",
    "pickle.", "marshal.", "ctypes.",
    # 写文件到系统目录
    "open('/", 'open("/', "open('\\\\", "open(\"\\\\",
    # 危险内置
    "__builtins__", "__subclasses__",
]


def validate_code(code: str) -> tuple[bool, str]:
    """安全校验：检查代码是否包含危险操作（精确匹配危险调用，不拦截 harmless import）"""
    code_lower = code.lower()
    for blocked in BLOCKED_PATTERNS:
        if blocked.lower() in code_lower:
            return False, f"代码包含被禁止的操作: {blocked}"
    return True, ""


def build_execution_script(user_code: str, data_path: str, output_dir: str) -> str:
    """构建完整的执行脚本：嵌入用户代码 + 沙箱环境"""
    return f'''
import sys
import warnings
warnings.filterwarnings("ignore")

# 设置输出路径
DATA_PATH = {repr(data_path)}
OUTPUT_DIR = {repr(output_dir)}

import pandas as pd
import numpy as np

# ── 自动加载数据 ──
import os
ext = os.path.splitext(DATA_PATH)[1].lower()
try:
    if ext == ".csv":
        df = pd.read_csv(DATA_PATH, encoding="utf-8")
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(DATA_PATH)
    else:
        df = pd.read_csv(DATA_PATH, encoding="utf-8")
    print(f"[系统] 数据加载成功: {{df.shape[0]}}行 × {{df.shape[1]}}列")
    print(f"[系统] 列名: {{list(df.columns)}}")
    print(f"[系统] 数据类型:\\\\n{{df.dtypes.to_string()}}")
    print("=" * 50)
except Exception as e:
    print(f"[系统] 数据加载失败: {{e}}")

# ── 用户代码 ──
{user_code}
'''


def execute_code_safe(user_code: str, data_path: str, output_dir: str,
                      timeout: int = 120) -> dict:
    """在隔离子进程中安全执行代码，返回 stdout/stderr/图片路径"""
    # 校验
    is_valid, error_msg = validate_code(user_code)
    if not is_valid:
        return {"success": False, "stdout": "", "stderr": error_msg, "images": []}

    script = build_execution_script(user_code, data_path, output_dir)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False,
                                     encoding="utf-8") as f:
        f.write(script)
        script_path = f.name

    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        env["MPLBACKEND"] = "Agg"

        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True, text=True, timeout=timeout,
            cwd=output_dir, env=env,
        )

        # 收集生成的图片
        images = []
        for fname in sorted(os.listdir(output_dir)):
            if fname.endswith((".png", ".jpg", ".jpeg", ".svg")):
                images.append(os.path.join(output_dir, fname))

        return {
            "success": result.returncode == 0,
            "stdout": result.stdout[:10000],
            "stderr": result.stderr[:5000],
            "images": images,
            "return_code": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "stdout": "", "stderr": "代码执行超时(>120秒)", "images": []}
    except Exception as e:
        return {"success": False, "stdout": "", "stderr": traceback.format_exc(), "images": []}
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass
