"""
LangGraph Agent 工作流 —— 智能数据分析的核心编排。
流程：意图解析 → 方法匹配(统计) → 代码生成 → 安全执行 → 结果解读 → 报告生成
"""

import os
import json
import re
from typing import TypedDict, Annotated
from pathlib import Path

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.tools.stat_tools import (
    STAT_REGISTRY, match_stat_method, validate_method_for_data, StatMethod
)
from app.agent.code_executor import execute_code_safe


# ════════════════════════════════════════════════════
# LLM 配置（API Key 从环境变量读取）
# ════════════════════════════════════════════════════

LLM = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro"),
    api_key=os.getenv("DEEPSEEK_API_KEY", ""),
    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    temperature=0.1,
    max_tokens=4096,
)

# ════════════════════════════════════════════════════
# 状态定义
# ════════════════════════════════════════════════════

class AgentState(TypedDict):
    messages: list[dict]
    data_path: str
    output_dir: str
    df_info: dict                    # {columns, dtypes, shape, head}
    user_query: str
    intent: str                      # basic | statistical | visualization | mixed
    matched_methods: list[str]       # 匹配到的统计方法key列表
    generated_code: str
    execution_result: dict
    stat_results: list[dict]         # 统计分析结果列表
    report_html: str
    error_count: int


# ════════════════════════════════════════════════════
# 节点1：意图理解
# ════════════════════════════════════════════════════

INTENT_PROMPT = """你是一个数据分析意图分类器。根据用户问题和数据信息，将意图分为以下类别并提取关键信息。

类别：
- basic: 基础数据操作（查看、筛选、排序、分组、汇总、描述统计）
- statistical: 统计检验与分析（相关性、差异检验、回归、正态性检验、卡方检验）
- visualization: 数据可视化（画图、图表、直方图、散点图、箱线图）
- mixed: 同时包含以上多种需求

数据信息：
- 列名及类型：{dtypes}
- 数据预览：{head}

用户问题：{query}

请返回JSON格式（只返回JSON，不要其他内容）：
{{"intent": "basic|statistical|visualization|mixed", "variables": ["涉及的关键列名"], "analysis_type": "具体分析类型的一句话描述", "reasoning": "分类理由"}}"""


def understand_intent(state: AgentState) -> AgentState:
    """解析用户意图，分类并提取关键变量"""
    query = state["user_query"]
    df_info = state["df_info"]

    prompt = INTENT_PROMPT.format(
        dtypes=json.dumps(df_info.get("dtypes", {}), ensure_ascii=False),
        head=json.dumps(df_info.get("head_preview", []), ensure_ascii=False),
        query=query,
    )

    response = LLM.invoke(prompt)
    try:
        content = response.content.strip()
        if "```" in content:
            content = re.sub(r"```\w*\n?", "", content).replace("```", "")
        result = json.loads(content)
    except json.JSONDecodeError:
        result = {"intent": "basic", "variables": [], "analysis_type": "通用分析", "reasoning": "JSON解析失败，降级为basic"}

    state["intent"] = result.get("intent", "basic")

    state["messages"].append({
        "role": "intent_parser",
        "content": json.dumps(result, ensure_ascii=False)
    })

    return state


# ════════════════════════════════════════════════════
# 节点2：统计方法匹配（仅statistical/mixed意图触发）
# ════════════════════════════════════════════════════

def match_statistical_methods(state: AgentState) -> AgentState:
    """将用户查询匹配到注册表中的统计方法（白名单约束）"""
    query = state["user_query"]
    df_info = state["df_info"]

    matched = match_stat_method(query)

    if not matched:
        # 兜底：检查是否有数值列，提供描述统计
        state["matched_methods"] = ["descriptive"]
        state["messages"].append({
            "role": "stat_matcher",
            "content": "未匹配到特定的统计检验方法，使用描述性统计作为默认分析。"
        })
        return state

    # 验证数据满足方法前提
    all_warnings = []
    for method in matched:
        warnings = validate_method_for_data(method, df_info)
        all_warnings.extend(warnings)

    method_keys = []
    for method in matched[:3]:  # 最多3个匹配方法
        for key, registered in STAT_REGISTRY.items():
            if registered.name == method.name:
                method_keys.append(key)
                break

    state["matched_methods"] = method_keys
    state["messages"].append({
        "role": "stat_matcher",
        "content": json.dumps({
            "matched_methods": [STAT_REGISTRY[k].name for k in method_keys],
            "warnings": all_warnings,
        }, ensure_ascii=False)
    })

    return state


# ════════════════════════════════════════════════════
# 节点3：代码生成
# ════════════════════════════════════════════════════

CODE_GEN_BASIC_PROMPT = """你是一个Python数据分析代码生成器。根据用户需求生成可执行的Pandas/Matplotlib代码。

数据文件路径：{data_path}
数据信息：{df_info}
输出目录（保存图表）：{output_dir}

用户需求：{query}

要求：
1. 数据已自动加载到变量 df 中（pd.read_csv/excel已完成），不要重新读取
2. 所有图表保存到 OUTPUT_DIR: plt.savefig(os.path.join(OUTPUT_DIR, "xxx.png"))
3. 使用 print() 输出关键结果
4. 使用中文显示（plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']）
5. 处理缺失值（df[...].dropna()）
6. 只输出Python代码，不要解释，不要markdown代码块标记

直接输出代码："""


CODE_GEN_STAT_PROMPT = """你是一个统计分析代码生成器。你必须**严格使用**以下注册过的统计方法模板生成代码。

已选统计方法及代码模板：
{method_templates}

数据文件路径：{data_path}
数据信息：{df_info}
输出目录（保存图表）：{output_dir}

用户需求：{query}

严格要求：
1. 数据已自动加载到变量 df 中，不要重新读取
2. 严格遵循上方模板中的代码结构，尤其是统计方法选择逻辑
3. **重要**：相关性分析必须先检验正态性，不正态则改用Spearman
4. 所有图表保存到 OUTPUT_DIR
5. 使用 print() 输出统计结果和解读
6. 使用中文显示
7. 处理缺失值
8. 只输出Python代码，不要markdown标记，不要解释

直接输出代码："""


def generate_code(state: AgentState) -> AgentState:
    """根据意图生成Python代码，统计类意图会注入注册表模板约束"""
    intent = state["intent"]
    query = state["user_query"]
    df_info = state["df_info"]
    matched = state.get("matched_methods", [])

    # 构建方法模板
    method_templates = ""
    if matched and intent in ("statistical", "mixed"):
        for key in matched:
            method = STAT_REGISTRY.get(key)
            if method:
                method_templates += f"\n### {method.name}\n前提: {', '.join(method.assumptions)}\n代码模板:\n{method.code_template}\n"
                method_templates += f"结果解读: {method.interpretation}\n"

    if intent in ("statistical", "mixed") and method_templates:
        prompt = CODE_GEN_STAT_PROMPT.format(
            method_templates=method_templates,
            data_path=state["data_path"],
            df_info=json.dumps(df_info, ensure_ascii=False),
            output_dir=state["output_dir"],
            query=query,
        )
    else:
        prompt = CODE_GEN_BASIC_PROMPT.format(
            data_path=state["data_path"],
            df_info=json.dumps(df_info, ensure_ascii=False),
            output_dir=state["output_dir"],
            query=query,
        )

    response = LLM.invoke(prompt)
    code = response.content.strip()

    # 清理可能的markdown标记
    if code.startswith("```"):
        code = re.sub(r"^```\w*\n?", "", code)
        code = re.sub(r"\n```$", "", code)

    state["generated_code"] = code
    state["messages"].append({"role": "code_generator", "content": code})
    return state


# ════════════════════════════════════════════════════
# 节点4：安全代码执行
# ════════════════════════════════════════════════════

def execute_code(state: AgentState) -> AgentState:
    """在安全沙箱中执行生成的代码"""
    result = execute_code_safe(
        user_code=state["generated_code"],
        data_path=state["data_path"],
        output_dir=state["output_dir"],
    )

    state["execution_result"] = result
    state["error_count"] = state.get("error_count", 0)

    if not result["success"]:
        state["error_count"] += 1
        state["messages"].append({
            "role": "executor",
            "content": f"执行失败 (第{state['error_count']}次): {result['stderr']}"
        })
    else:
        state["messages"].append({
            "role": "executor",
            "content": f"执行成功:\n{result['stdout']}"
        })

    return state


# ════════════════════════════════════════════════════
# 节点5：结果解读
# ════════════════════════════════════════════════════

INTERPRET_PROMPT = """你是一个统计分析解读专家。将代码执行结果翻译成用户可以理解的中文解读。

数据信息：{df_info}
用户原始问题：{query}
意图类型：{intent}
使用的统计方法：{methods}

代码执行输出：
{stdout}

错误信息（如有）：
{stderr}

请生成一份清晰的分析解读，包括：
1. 发现了什么（关键数字和结论）
2. 统计学含义（如果有统计检验，解读p值和效应量）
3. 业务/实际建议
4. 需要注意的局限性

要求通俗易懂，让非统计学背景的人也能理解。用Markdown格式。
字数控制在300-800字。"""


def interpret_results(state: AgentState) -> AgentState:
    """对执行结果进行解读，生成自然语言解释"""
    result = state["execution_result"]
    matched = state.get("matched_methods", [])

    method_names = [STAT_REGISTRY[k].name for k in matched if k in STAT_REGISTRY]

    prompt = INTERPRET_PROMPT.format(
        df_info=json.dumps(state["df_info"], ensure_ascii=False),
        query=state["user_query"],
        intent=state["intent"],
        methods=", ".join(method_names) if method_names else "描述性统计",
        stdout=result.get("stdout", ""),
        stderr=result.get("stderr", ""),
    )

    response = LLM.invoke(prompt)
    interpretation = response.content.strip()

    state["messages"].append({
        "role": "interpreter",
        "content": interpretation,
    })

    return state


# ════════════════════════════════════════════════════
# 节点6：报告生成
# ════════════════════════════════════════════════════

def generate_report(state: AgentState) -> AgentState:
    """将所有分析结果整合为HTML报告"""
    from app.tools.report_generator import build_html_report
    report_html = build_html_report(state)
    state["report_html"] = report_html
    return state


# ════════════════════════════════════════════════════
# 条件路由
# ════════════════════════════════════════════════════

def route_after_intent(state: AgentState) -> str:
    """意图解析后的路由"""
    intent = state["intent"]
    if intent in ("statistical", "mixed"):
        return "match_methods"
    return "generate_code"


def route_after_execute(state: AgentState) -> str:
    """执行后的路由：失败则重试（最多3次），成功则解读"""
    if not state["execution_result"]["success"] and state["error_count"] < 3:
        return "generate_code"
    return "interpret"


# ════════════════════════════════════════════════════
# 构建Graph
# ════════════════════════════════════════════════════

def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("understand_intent", understand_intent)
    workflow.add_node("match_methods", match_statistical_methods)
    workflow.add_node("generate_code", generate_code)
    workflow.add_node("execute_code", execute_code)
    workflow.add_node("interpret_results", interpret_results)
    workflow.add_node("generate_report", generate_report)

    # 设置入口
    workflow.set_entry_point("understand_intent")

    # 添加边
    workflow.add_conditional_edges(
        "understand_intent",
        route_after_intent,
        {
            "match_methods": "match_methods",
            "generate_code": "generate_code",
        }
    )
    workflow.add_edge("match_methods", "generate_code")
    workflow.add_edge("generate_code", "execute_code")
    workflow.add_conditional_edges(
        "execute_code",
        route_after_execute,
        {
            "generate_code": "generate_code",
            "interpret": "interpret_results",
        }
    )
    workflow.add_edge("interpret_results", "generate_report")
    workflow.add_edge("generate_report", END)

    # 编译（带记忆）
    memory = MemorySaver()
    compiled = workflow.compile(checkpointer=memory)

    return compiled


# 全局编译好的Graph实例
agent_graph = build_graph()
