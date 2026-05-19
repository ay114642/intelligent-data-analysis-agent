"""
报告生成器 —— 将分析结果、图表和解读整合为图文并茂的HTML报告。
"""

import json
import os
import base64
from datetime import datetime
from pathlib import Path


def _img_to_base64(img_path: str) -> str:
    """将图片文件转为base64内嵌"""
    try:
        with open(img_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return ""


def build_html_report(state: dict) -> str:
    """根据Agent状态生成完整的HTML分析报告"""
    df_info = state.get("df_info", {})
    query = state.get("user_query", "")
    intent = state.get("intent", "basic")
    execution = state.get("execution_result", {})
    matched_methods = state.get("matched_methods", [])
    messages = state.get("messages", [])

    # 提取各阶段内容
    interpretation = ""
    for msg in messages:
        if msg.get("role") == "interpreter":
            interpretation = msg.get("content", "")
            break

    intent_info = ""
    for msg in messages:
        if msg.get("role") == "intent_parser":
            intent_info = msg.get("content", "")
            break

    # 构建图片
    images_html = ""
    for img_path in execution.get("images", []):
        b64 = _img_to_base64(img_path)
        if b64:
            ext = os.path.splitext(img_path)[1].lower()
            mime = "image/png" if ext == ".png" else "image/jpeg" if ext in (".jpg", ".jpeg") else "image/svg+xml"
            images_html += f'''
            <div class="chart-container">
                <img src="data:{mime};base64,{b64}" alt="分析图表" />
                <p class="chart-caption">{os.path.basename(img_path)}</p>
            </div>'''

    # 统计方法卡片
    method_cards = ""
    from app.tools.stat_tools import STAT_REGISTRY
    for key in matched_methods:
        method = STAT_REGISTRY.get(key)
        if method:
            method_cards += f'''
            <div class="method-card">
                <h4>{method.name}</h4>
                <p class="method-desc">{method.description}</p>
                <div class="assumptions">
                    <strong>前提条件：</strong>
                    <ul>{"".join(f"<li>{a}</li>" for a in method.assumptions)}</ul>
                </div>
            </div>'''

    # 构建执行输出
    stdout = execution.get("stdout", "")
    stderr = execution.get("stderr", "")

    # 转义HTML
    stdout_escaped = stdout.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    stderr_escaped = stderr.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>智能数据分析报告</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background: #f5f7fa; color: #2c3e50; line-height: 1.8; }}
  .container {{ max-width: 1000px; margin: 0 auto; padding: 20px; }}

  /* Header */
  .header {{ background: linear-gradient(135deg, #1a73e8, #0d47a1); color: white; padding: 50px 30px; border-radius: 16px; margin-bottom: 30px; }}
  .header h1 {{ font-size: 2em; margin-bottom: 10px; }}
  .header .meta {{ opacity: 0.85; font-size: 0.9em; }}

  /* Sections */
  .section {{ background: white; border-radius: 12px; padding: 30px; margin-bottom: 24px; box-shadow: 0 2px 12px rgba(0,0,0,0.06); }}
  .section h2 {{ font-size: 1.4em; color: #1a73e8; margin-bottom: 16px; padding-bottom: 8px; border-bottom: 2px solid #e8f0fe; }}

  /* Method Cards */
  .method-card {{ background: #f8fafd; border-left: 4px solid #1a73e8; padding: 16px 20px; margin-bottom: 12px; border-radius: 0 8px 8px 0; }}
  .method-card h4 {{ color: #1a73e8; font-size: 1.1em; margin-bottom: 4px; }}
  .method-desc {{ color: #5f6368; font-size: 0.95em; margin-bottom: 8px; }}
  .assumptions {{ font-size: 0.85em; color: #666; }}
  .assumptions ul {{ margin-left: 20px; }}

  /* Charts */
  .chart-container {{ text-align: center; margin: 20px 0; }}
  .chart-container img {{ max-width: 100%; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
  .chart-caption {{ color: #888; font-size: 0.85em; margin-top: 8px; }}

  /* Code output */
  .output-block {{ background: #1e1e1e; color: #d4d4d4; padding: 20px; border-radius: 8px; overflow-x: auto; font-family: "Consolas", "Courier New", monospace; font-size: 0.85em; white-space: pre-wrap; max-height: 500px; overflow-y: auto; }}
  .stderr-block {{ background: #fff3f3; color: #c62828; padding: 20px; border-radius: 8px; border-left: 4px solid #c62828; }}

  /* Interpretation */
  .interpretation {{ font-size: 1.05em; line-height: 2; }}
  .interpretation h3 {{ color: #333; margin: 16px 0 8px; }}
  .interpretation ul, .interpretation ol {{ margin-left: 24px; }}
  .interpretation code {{ background: #f0f0f0; padding: 2px 6px; border-radius: 4px; font-size: 0.9em; }}

  /* Footer */
  .footer {{ text-align: center; color: #999; padding: 30px; font-size: 0.85em; }}
</style>
</head>
<body>
<div class="container">

  <!-- 报告头部 -->
  <div class="header">
    <h1>智能数据分析报告</h1>
    <div class="meta">
      <p>生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
      <p>分析类型：{intent} | 数据维度：{df_info.get('shape', 'N/A')}</p>
    </div>
  </div>

  <!-- 分析问题 -->
  <div class="section">
    <h2>分析问题</h2>
    <p style="font-size:1.1em;color:#555;">{query}</p>
  </div>

  <!-- 数据概览 -->
  <div class="section">
    <h2>数据概览</h2>
    <table style="width:100%;border-collapse:collapse;">
      <tr><td style="padding:8px;color:#666;">数据形状</td><td style="padding:8px;">{df_info.get('shape', 'N/A')}</td></tr>
      <tr><td style="padding:8px;color:#666;">列名</td><td style="padding:8px;">{', '.join(df_info.get('columns', []))}</td></tr>
      <tr><td style="padding:8px;color:#666;">数据类型</td><td style="padding:8px;font-size:0.9em;">{json.dumps(df_info.get('dtypes', {}), ensure_ascii=False)}</td></tr>
    </table>
  </div>

  <!-- 统计方法 -->
  {f'<div class="section"><h2>统计方法</h2>{method_cards}</div>' if method_cards else ''}

  <!-- 分析结果 -->
  <div class="section">
    <h2>分析结果与图表</h2>
    {images_html if images_html else '<p style="color:#888;">（无图表输出）</p>'}
    <h3 style="margin-top:20px;color:#555;">代码执行输出</h3>
    <div class="output-block">{stdout_escaped if stdout_escaped else '（无输出）'}</div>
    {'<h3 style="margin-top:20px;color:#c62828;">错误信息</h3><div class="stderr-block">' + stderr_escaped + '</div>' if stderr_escaped else ''}
  </div>

  <!-- 结果解读 -->
  <div class="section">
    <h2>结果解读</h2>
    <div class="interpretation">{interpretation.replace(chr(10), '<br>') if interpretation else '<p style="color:#888;">（无解读）</p>'}</div>
  </div>

  <div class="footer">
    <p>智能数据分析Agent | Powered by DeepSeek + LangGraph | {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
  </div>

</div>
</body>
</html>'''

    return html
