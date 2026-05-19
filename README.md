# 智能数据分析 Agent

基于 LangGraph + DeepSeek 的智能数据分析系统。上传 CSV/Excel，用自然语言提问，Agent 自动完成统计分析并生成图文报告。

## 功能

- **意图理解**：自然语言解析，自动识别基础查询、统计检验、可视化三类需求
- **代码生成与执行**：LLM 生成 Python 代码，安全沙箱中执行
- **统计方法校验**：白名单注册表约束，防止 LLM 幻觉胡乱选择统计方法
- **报告生成**：分析结果 + 图表整合为图文并茂的 HTML 报告

## 统计方法支持

| 类别 | 方法 |
|------|------|
| 相关性 | Pearson、Spearman |
| 差异检验 | 独立样本 t 检验、配对 t 检验、Mann-Whitney U、ANOVA、Kruskal-Wallis |
| 分布检验 | Shapiro-Wilk 正态性检验、卡方独立性检验 |
| 回归 | 简单线性回归 |
| 描述统计 | 均值、标准差、分位数、偏度、峰度 |

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env 填写你的 DEEPSEEK_API_KEY

# 3. 启动
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 4. 访问 http://localhost:8000
```

或直接双击 `start.bat`。

## 架构

```
用户提问
  → [意图理解]        LLM 解析自然语言意图
  → [统计方法匹配]      白名单注册表约束（仅统计类问题）
  → [代码生成]         注入方法模板，约束代码格式
  → [安全执行]         沙箱子进程，导入白名单 + 危险调用拦截
  → [结果解读]         p 值、效应量 → 业务语言
  → [报告生成]         HTML 图文报告
```

## 技术栈

- LangChain / LangGraph — Agent 编排
- FastAPI — Web 后端
- Pandas / Matplotlib / Seaborn — 数据处理与可视化
- SciPy / Statsmodels — 统计检验
- DeepSeek API — LLM

## 项目结构

```
agent1/
├── app/
│   ├── main.py                  # FastAPI 入口 + Web UI
│   ├── models.py                # Pydantic 模型
│   ├── agent/
│   │   ├── graph.py             # LangGraph 工作流
│   │   └── code_executor.py     # 安全沙箱
│   └── tools/
│       ├── stat_tools.py        # 统计方法注册表（核心）
│       └── report_generator.py  # HTML 报告生成
├── uploads/                     # 上传文件
├── outputs/                     # 生成的报告和图表
├── start.bat                    # Windows 一键启动
└── requirements.txt
```
