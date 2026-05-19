"""
FastAPI 主入口 —— 智能数据分析Agent的Web后端
启动: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import uuid
import json
import shutil
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
load_dotenv(os.path.join(Path(__file__).resolve().parent.parent, ".env"))

import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.models import AnalyseRequest, AnalyseResponse, SessionInfo
from app.agent.graph import agent_graph

# ════════════════════════════════════════════════════
# 初始化
# ════════════════════════════════════════════════════

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="智能数据分析Agent", version="1.0.0", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件服务
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "app" / "static")), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

# 会话存储（生产环境可换Redis）
sessions: dict[str, dict] = {}


# ════════════════════════════════════════════════════
# 数据加载
# ════════════════════════════════════════════════════

def load_data_info(file_path: str) -> dict:
    """加载文件并提取元信息"""
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".csv":
            df = pd.read_csv(file_path, encoding="utf-8")
        elif ext in (".xlsx", ".xls"):
            df = pd.read_excel(file_path)
        else:
            df = pd.read_csv(file_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding="gbk")

    # 类型转换（把numpy类型转为Python原生类型）
    dtypes_clean = {}
    for col, dtype in df.dtypes.items():
        dtypes_clean[col] = str(dtype)

    return {
        "columns": list(df.columns),
        "dtypes": dtypes_clean,
        "shape": f"{df.shape[0]}行 × {df.shape[1]}列",
        "head_preview": df.head(5).to_dict(orient="records"),
    }


# ════════════════════════════════════════════════════
# API: 上传文件
# ════════════════════════════════════════════════════

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """上传CSV/Excel文件，创建分析会话"""
    if not file.filename:
        raise HTTPException(400, "请选择要上传的文件")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in (".csv", ".xlsx", ".xls"):
        raise HTTPException(400, "仅支持CSV和Excel文件（.csv / .xlsx / .xls）")

    session_id = uuid.uuid4().hex[:12]
    safe_name = f"{session_id}_{file.filename}"
    save_path = UPLOAD_DIR / safe_name

    content = await file.read()
    save_path.write_bytes(content)

    # 加载并提取数据信息
    df_info = load_data_info(str(save_path))

    # 创建输出子目录
    session_output = OUTPUT_DIR / session_id
    session_output.mkdir(exist_ok=True)

    sessions[session_id] = {
        "data_path": str(save_path),
        "output_dir": str(session_output),
        "filename": file.filename,
        "df_info": df_info,
        "created_at": datetime.now().isoformat(),
        "messages": [],
    }

    return {
        "session_id": session_id,
        "filename": file.filename,
        "shape": df_info["shape"],
        "columns": df_info["columns"],
        "dtypes": df_info["dtypes"],
    }


# ════════════════════════════════════════════════════
# API: 会话信息
# ════════════════════════════════════════════════════

@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    """获取会话信息"""
    s = sessions.get(session_id)
    if not s:
        raise HTTPException(404, "会话不存在或已过期")
    return {
        "session_id": session_id,
        "filename": s["filename"],
        "df_info": s["df_info"],
        "created_at": s["created_at"],
    }


# ════════════════════════════════════════════════════
# API: 执行分析（核心接口）
# ════════════════════════════════════════════════════

@app.post("/api/analyse", response_model=AnalyseResponse)
async def analyse(req: AnalyseRequest):
    """执行数据分析 —— 核心API"""
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(404, "会话不存在，请先上传文件")

    # 构建Agent初始状态
    initial_state = {
        "messages": session.get("messages", []),
        "data_path": session["data_path"],
        "output_dir": session["output_dir"],
        "df_info": session["df_info"],
        "user_query": req.query,
        "intent": "",
        "matched_methods": [],
        "generated_code": "",
        "execution_result": {},
        "stat_results": [],
        "report_html": "",
        "error_count": 0,
    }

    # 配置LangGraph执行
    config = {"configurable": {"thread_id": req.session_id}}

    try:
        # 运行Agent工作流
        final_state = agent_graph.invoke(initial_state, config)
    except Exception as e:
        return AnalyseResponse(
            session_id=req.session_id,
            intent="error",
            error=f"Agent执行异常: {str(e)}",
        )

    # 保存报告
    report_path = Path(session["output_dir"]) / "report.html"
    report_html = final_state.get("report_html", "")
    if report_html:
        report_path.write_text(report_html, encoding="utf-8")

    # 更新会话记录
    session["messages"] = final_state.get("messages", [])
    session["last_query"] = req.query
    session["last_intent"] = final_state.get("intent", "")

    # 从messages中提取解读
    interpretation = ""
    for msg in reversed(final_state.get("messages", [])):
        if msg.get("role") == "interpreter":
            interpretation = msg.get("content", "")
            break

    execution = final_state.get("execution_result", {})

    from app.tools.stat_tools import STAT_REGISTRY as registry
    matched_names = []
    for k in final_state.get("matched_methods", []):
        m = registry.get(k)
        matched_names.append(m.name if m else k)

    return AnalyseResponse(
        session_id=req.session_id,
        intent=final_state.get("intent", "unknown"),
        matched_methods=matched_names,
        execution_stdout=execution.get("stdout", ""),
        execution_stderr=execution.get("stderr", ""),
        has_images=bool(execution.get("images", [])),
        interpretation=interpretation,
        report_url=f"/outputs/{req.session_id}/report.html",
    )


# ════════════════════════════════════════════════════
# API: 获取报告
# ════════════════════════════════════════════════════

@app.get("/api/report/{session_id}")
async def get_report(session_id: str):
    """获取生成的分析报告"""
    report_path = OUTPUT_DIR / session_id / "report.html"
    if not report_path.exists():
        raise HTTPException(404, "报告尚未生成，请先执行分析")
    return FileResponse(str(report_path), media_type="text/html")


# ════════════════════════════════════════════════════
# 主页（Web界面）
# ════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def index():
    """分析平台主页"""
    return '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>智能数据分析Agent</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background: #f0f2f5; min-height: 100vh; }
  .app { max-width: 1200px; margin: 0 auto; padding: 20px; }

  /* 顶部 */
  .header { text-align: center; padding: 40px 20px 30px; }
  .header h1 { font-size: 2.2em; color: #1a73e8; margin-bottom: 8px; }
  .header p { color: #666; font-size: 1.05em; }

  /* 两栏布局 */
  .main-grid { display: grid; grid-template-columns: 380px 1fr; gap: 20px; }
  @media (max-width: 800px) { .main-grid { grid-template-columns: 1fr; } }

  /* 卡片 */
  .card { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 20px; }

  /* 上传区 */
  .upload-zone { border: 2px dashed #c0c0c0; border-radius: 12px; padding: 40px; text-align: center; cursor: pointer; transition: all 0.2s; }
  .upload-zone:hover, .upload-zone.drag-over { border-color: #1a73e8; background: #f8faff; }
  .upload-zone input { display: none; }
  .upload-icon { font-size: 3em; margin-bottom: 12px; color: #999; }

  /* 数据预览 */
  .data-info { font-size: 0.9em; }
  .data-info .label { color: #888; }
  .data-info table { width: 100%; border-collapse: collapse; font-size: 0.85em; margin-top: 8px; }
  .data-info td, .data-info th { padding: 6px 8px; border-bottom: 1px solid #eee; text-align: left; }
  .data-info th { background: #f8f9fa; font-weight: 600; }

  /* 输入区 */
  .query-input { width: 100%; padding: 14px 16px; border: 1px solid #ddd; border-radius: 10px; font-size: 1em; resize: vertical; min-height: 80px; font-family: inherit; }
  .query-input:focus { outline: none; border-color: #1a73e8; box-shadow: 0 0 0 3px rgba(26,115,232,0.1); }
  .btn { padding: 12px 24px; border: none; border-radius: 10px; font-size: 1em; cursor: pointer; transition: all 0.2s; font-weight: 600; }
  .btn-primary { background: #1a73e8; color: white; width: 100%; margin-top: 12px; }
  .btn-primary:hover { background: #1557b0; }
  .btn-primary:disabled { background: #a0c4f1; cursor: not-allowed; }

  /* 快捷提问 */
  .quick-asks { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .quick-tag { background: #e8f0fe; color: #1a73e8; padding: 6px 14px; border-radius: 20px; font-size: 0.85em; cursor: pointer; border: none; transition: all 0.2s; }
  .quick-tag:hover { background: #d2e3fc; }

  /* 结果区 */
  .result-empty { text-align: center; padding: 60px 20px; color: #bbb; }
  .result-empty .icon { font-size: 4em; margin-bottom: 12px; }
  .output-box { background: #1e1e1e; color: #d4d4d4; padding: 16px; border-radius: 8px; font-family: "Consolas", "Courier New", monospace; font-size: 0.85em; white-space: pre-wrap; max-height: 400px; overflow: auto; }
  .stderr-box { background: #fff3f3; color: #c62828; padding: 16px; border-radius: 8px; border-left: 4px solid #c62828; margin-top: 8px; }
  .interp-box { background: #f8fafd; padding: 20px; border-radius: 8px; line-height: 2; margin-top: 12px; border-left: 4px solid #1a73e8; }

  /* 加载动画 */
  .spinner { display: inline-block; width: 20px; height: 20px; border: 3px solid rgba(255,255,255,0.3); border-top-color: white; border-radius: 50%; animation: spin 0.6s linear infinite; margin-right: 8px; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* 标签 */
  .badge { display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 0.8em; font-weight: 600; }
  .badge-stat { background: #e8f5e9; color: #2e7d32; }
  .badge-basic { background: #e3f2fd; color: #1565c0; }
  .badge-viz { background: #fff3e0; color: #e65100; }

  /* Tabs */
  .tabs { display: flex; gap: 0; margin-bottom: 16px; border-bottom: 2px solid #eee; }
  .tab { padding: 10px 20px; cursor: pointer; border: none; background: none; font-size: 0.95em; color: #888; border-bottom: 2px solid transparent; margin-bottom: -2px; transition: all 0.2s; }
  .tab.active { color: #1a73e8; border-bottom-color: #1a73e8; font-weight: 600; }
  .tab-content { display: none; }
  .tab-content.active { display: block; }
</style>
</head>
<body>
<div class="app">

  <div class="header">
    <h1>📊 智能数据分析Agent</h1>
    <p>上传数据 → 自然语言提问 → AI自动分析 → 生成报告</p>
  </div>

  <div class="main-grid">
    <!-- 左侧面板 -->
    <div>
      <div class="card">
        <h3 style="margin-bottom:12px;">1. 上传数据文件</h3>
        <div class="upload-zone" id="uploadZone" onclick="document.getElementById('fileInput').click()">
          <div class="upload-icon">📁</div>
          <p id="uploadText">点击上传 CSV / Excel 文件</p>
          <input type="file" id="fileInput" accept=".csv,.xlsx,.xls" onchange="handleUpload(event)" />
        </div>
        <div id="dataPreview" style="margin-top:12px;display:none;"></div>
      </div>

      <div class="card" id="queryCard" style="display:none;">
        <h3 style="margin-bottom:12px;">2. 输入分析问题</h3>
        <textarea class="query-input" id="queryInput" placeholder="例如：&#10;- 这两个变量相关吗？&#10;- 各组之间是否存在显著差异？&#10;- 帮我画一下收入分布的直方图&#10;- 数据的基本统计量是什么？"></textarea>
        <div class="quick-asks">
          <button class="quick-tag" onclick="setQuery('数据的基本统计量有哪些？')">📋 描述统计</button>
          <button class="quick-tag" onclick="setQuery('各个数值列之间相关吗？')">🔗 相关性分析</button>
          <button class="quick-tag" onclick="setQuery('数据是否符合正态分布？')">📈 正态性检验</button>
          <button class="quick-tag" onclick="setQuery('帮我画出所有数值列的分布图')">📊 数据可视化</button>
        </div>
        <button class="btn btn-primary" id="analyseBtn" onclick="runAnalysis()">
          🚀 开始分析
        </button>
      </div>
    </div>

    <!-- 右侧结果 -->
    <div>
      <div class="card" id="resultCard">
        <div class="tabs" id="tabBar" style="display:none;">
          <button class="tab active" data-tab="output">📝 执行输出</button>
          <button class="tab" data-tab="interpret">💡 结果解读</button>
          <button class="tab" data-tab="report">📄 报告预览</button>
        </div>
        <div class="tab-content active" id="tab-output"></div>
        <div class="tab-content" id="tab-interpret"></div>
        <div class="tab-content" id="tab-report"></div>
        <div class="result-empty" id="resultEmpty">
          <div class="icon">🔍</div>
          <p>上传数据并提问后，分析结果会显示在这里</p>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let sessionId = null;

function handleUpload(e) {
  const file = e.target.files[0];
  if (!file) return;

  const form = new FormData();
  form.append("file", file);

  document.getElementById("uploadText").textContent = "上传中...";

  fetch("/api/upload", { method: "POST", body: form })
    .then(r => r.json())
    .then(data => {
      if (data.session_id) {
        sessionId = data.session_id;
        document.getElementById("uploadText").textContent = "✅ " + file.name + " (" + data.shape + ")";
        document.getElementById("queryCard").style.display = "block";

        let preview = "<div class='data-info'><strong>数据预览</strong><table><tr>";
        data.columns.forEach(c => preview += "<th>" + c + "</th>");
        preview += "</tr><tr>";
        data.columns.forEach(c => {
          const dt = data.dtypes[c] || "";
          preview += "<td style='font-size:0.8em;color:#888;'>" + dt.replace("float64","数值").replace("int64","整数").replace("object","文本") + "</td>";
        });
        preview += "</tr></table></div>";
        document.getElementById("dataPreview").innerHTML = preview;
        document.getElementById("dataPreview").style.display = "block";
      } else {
        document.getElementById("uploadText").textContent = "⚠️ 上传失败，请重试";
      }
    })
    .catch(err => {
      document.getElementById("uploadText").textContent = "⚠️ 上传失败: " + err;
    });
}

function setQuery(text) {
  document.getElementById("queryInput").value = text;
}

function runAnalysis() {
  const query = document.getElementById("queryInput").value.trim();
  if (!query) { alert("请输入分析问题"); return; }
  if (!sessionId) { alert("请先上传数据文件"); return; }

  const btn = document.getElementById("analyseBtn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>分析中...';
  document.getElementById("resultEmpty").style.display = "none";
  document.getElementById("tabBar").style.display = "flex";

  // 切换到output tab
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  document.querySelector('[data-tab="output"]').classList.add("active");
  document.querySelectorAll(".tab-content").forEach(t => t.classList.remove("active"));
  document.getElementById("tab-output").classList.add("active");
  document.getElementById("tab-output").innerHTML = '<div class="output-box">⏳ Agent正在分析，请稍候...</div>';

  fetch("/api/analyse", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, query: query })
  })
    .then(r => r.json())
    .then(data => {
      btn.disabled = false;
      btn.innerHTML = "🚀 开始分析";

      // Tab: Output
      let outHtml = "";
      if (data.intent) {
        const badge = data.intent === "statistical" ? "badge-stat" : data.intent === "visualization" ? "badge-viz" : "badge-basic";
        outHtml += "<p>意图: <span class='badge " + badge + "'>" + data.intent + "</span> | 方法: " + (data.matched_methods?.join(", ") || "无") + "</p>";
      }
      if (data.execution_stdout) {
        outHtml += "<h4 style='margin:12px 0 8px;'>执行输出:</h4><div class='output-box'>" + escapeHtml(data.execution_stdout) + "</div>";
      }
      if (data.execution_stderr) {
        outHtml += "<h4 style='margin:12px 0 8px;color:#c62828;'>错误:</h4><div class='stderr-box'>" + escapeHtml(data.execution_stderr) + "</div>";
      }
      if (data.error) {
        outHtml += "<div class='stderr-box'>" + escapeHtml(data.error) + "</div>";
      }
      document.getElementById("tab-output").innerHTML = outHtml || "<p style='color:#888;'>无输出</p>";

      // Tab: Interpret
      if (data.interpretation) {
        document.getElementById("tab-interpret").innerHTML = "<div class='interp-box'>" + data.interpretation.replace(/\\n/g, "<br>") + "</div>";
      } else {
        document.getElementById("tab-interpret").innerHTML = "<p style='color:#888;'>暂无需解读的内容</p>";
      }

      // Tab: Report
      if (data.report_url) {
        document.getElementById("tab-report").innerHTML = "<iframe src='" + data.report_url + "' style='width:100%;height:600px;border:none;border-radius:8px;'></iframe>";
      }
    })
    .catch(err => {
      btn.disabled = false;
      btn.innerHTML = "🚀 开始分析";
      document.getElementById("tab-output").innerHTML = "<div class='stderr-box'>请求失败: " + err + "</div>";
    });
}

function escapeHtml(text) {
  if (!text) return "";
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// Tab切换
document.getElementById("tabBar").addEventListener("click", function(e) {
  if (e.target.classList.contains("tab")) {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    e.target.classList.add("active");
    document.querySelectorAll(".tab-content").forEach(t => t.classList.remove("active"));
    document.getElementById("tab-" + e.target.dataset.tab).classList.add("active");
  }
});

// 拖拽上传
const zone = document.getElementById("uploadZone");
zone.addEventListener("dragover", e => { e.preventDefault(); zone.classList.add("drag-over"); });
zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
zone.addEventListener("drop", e => {
  e.preventDefault();
  zone.classList.remove("drag-over");
  document.getElementById("fileInput").files = e.dataTransfer.files;
  handleUpload({ target: { files: e.dataTransfer.files } });
});
</script>
</body>
</html>'''


# ════════════════════════════════════════════════════
# 启动入口
# ════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
