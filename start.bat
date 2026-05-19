@echo off
chcp 65001 >nul
echo ============================================
echo   智能数据分析Agent - 启动中...
echo ============================================
echo.
cd /d "E:\quant\agent1"

:: 检查依赖（使用清华镜像源）
echo [1/2] 检查Python依赖...
pip install -r requirements.txt -q -i https://pypi.tuna.tsinghua.edu.cn/simple 2>nul
echo       依赖就绪

:: 启动服务
echo [2/2] 启动FastAPI服务...
echo.
echo   访问地址: http://localhost:8000
echo   API文档:  http://localhost:8000/docs
echo.
echo ============================================
echo.

start "" http://localhost:8000
uvicorn app.main:app --host 0.0.0.0 --port 8000

pause
