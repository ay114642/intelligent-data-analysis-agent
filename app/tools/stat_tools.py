"""
统计方法注册表 —— 防止Agent幻觉的核心约束层。
白名单机制：只有注册在此处的统计方法才可被Agent调用。
每种方法附带：适用条件、假设前提、参数签名、解读模板。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Any


class StatCategory(Enum):
    CORRELATION = "correlation"       # 相关性分析
    DIFFERENCE = "difference"         # 差异检验
    DISTRIBUTION = "distribution"     # 分布检验
    REGRESSION = "regression"         # 回归分析
    DESCRIPTIVE = "descriptive"       # 描述统计


@dataclass
class StatMethod:
    """注册表中每个统计方法的元数据"""
    name: str                        # 方法名，如 "Pearson相关系数"
    func: Callable                   # Python实现函数
    category: StatCategory
    keywords: list[str]              # 触发关键词
    description: str                 # 一句话说明
    assumptions: list[str]           # 使用前提/假设
    params: dict[str, str]           # 参数说明
    interpretation: str              # 结果解读模板
    code_template: str               # 标准代码模板（强制约束生成格式）


# ════════════════════════════════════════════════════
# 底层统计函数实现（纯函数，不依赖外部状态）
# ════════════════════════════════════════════════════

def _pearson_r(x, y) -> dict:
    """Pearson相关系数 + 显著性检验"""
    from scipy import stats
    r, p = stats.pearsonr(x, y)
    n = len(x)
    return {
        "method": "Pearson相关系数",
        "correlation": round(r, 4),
        "p_value": round(p, 6),
        "sample_size": n,
        "significant": p < 0.05,
        "strength": _interpret_corr_strength(abs(r)),
    }


def _spearman_rho(x, y) -> dict:
    """Spearman秩相关系数"""
    from scipy import stats
    rho, p = stats.spearmanr(x, y)
    n = len(x)
    return {
        "method": "Spearman秩相关系数",
        "correlation": round(rho, 4),
        "p_value": round(p, 6),
        "sample_size": n,
        "significant": p < 0.05,
        "strength": _interpret_corr_strength(abs(rho)),
    }


def _ttest_independent(x, y) -> dict:
    """独立样本t检验"""
    from scipy import stats
    t_stat, p = stats.ttest_ind(x, y)
    return {
        "method": "独立样本t检验",
        "statistic": round(t_stat, 4),
        "p_value": round(p, 6),
        "significant": p < 0.05,
        "cohens_d": round(_cohens_d(x, y), 4),
    }


def _ttest_paired(x, y) -> dict:
    """配对样本t检验"""
    from scipy import stats
    t_stat, p = stats.ttest_rel(x, y)
    return {
        "method": "配对样本t检验",
        "statistic": round(t_stat, 4),
        "p_value": round(p, 6),
        "significant": p < 0.05,
    }


def _mann_whitney(x, y) -> dict:
    """Mann-Whitney U检验（非参数）"""
    from scipy import stats
    u_stat, p = stats.mannwhitneyu(x, y, alternative='two-sided')
    return {
        "method": "Mann-Whitney U检验",
        "statistic": round(u_stat, 4),
        "p_value": round(p, 6),
        "significant": p < 0.05,
    }


def _anova_oneway(*groups) -> dict:
    """单因素方差分析"""
    from scipy import stats
    f_stat, p = stats.f_oneway(*groups)
    return {
        "method": "单因素方差分析(ANOVA)",
        "f_statistic": round(f_stat, 4),
        "p_value": round(p, 6),
        "significant": p < 0.05,
        "num_groups": len(groups),
    }


def _kruskal_wallis(*groups) -> dict:
    """Kruskal-Wallis检验（非参数ANOVA）"""
    from scipy import stats
    h_stat, p = stats.kruskal(*groups)
    return {
        "method": "Kruskal-Wallis检验",
        "h_statistic": round(h_stat, 4),
        "p_value": round(p, 6),
        "significant": p < 0.05,
        "num_groups": len(groups),
    }


def _chi_square(observed) -> dict:
    """卡方独立性检验"""
    from scipy import stats
    chi2, p, dof, expected = stats.chi2_contingency(observed)
    return {
        "method": "卡方独立性检验",
        "chi2": round(chi2, 4),
        "p_value": round(p, 6),
        "degrees_of_freedom": dof,
        "significant": p < 0.05,
    }


def _shapiro_wilk(x) -> dict:
    """Shapiro-Wilk正态性检验"""
    from scipy import stats
    w, p = stats.shapiro(x[:5000])  # 上限5000条
    return {
        "method": "Shapiro-Wilk正态性检验",
        "statistic": round(w, 4),
        "p_value": round(p, 6),
        "normal": p >= 0.05,
    }


def _linear_regression(x, y) -> dict:
    """简单线性回归"""
    from scipy import stats
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    return {
        "method": "简单线性回归",
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "r_squared": round(r_value ** 2, 4),
        "correlation": round(r_value, 4),
        "p_value": round(p_value, 6),
        "significant": p_value < 0.05,
    }


def _descriptive_stats(x) -> dict:
    """描述性统计"""
    import numpy as np
    return {
        "method": "描述性统计",
        "count": int(len(x)),
        "mean": round(float(np.mean(x)), 4),
        "std": round(float(np.std(x, ddof=1)), 4),
        "min": round(float(np.min(x)), 4),
        "q25": round(float(np.percentile(x, 25)), 4),
        "median": round(float(np.median(x)), 4),
        "q75": round(float(np.percentile(x, 75)), 4),
        "max": round(float(np.max(x)), 4),
        "skewness": round(float(_skewness(x)), 4),
        "kurtosis": round(float(_kurtosis(x)), 4),
    }


# ════════════════════════════════════════════════════
# 辅助函数
# ════════════════════════════════════════════════════

def _interpret_corr_strength(r_abs: float) -> str:
    if r_abs < 0.3:
        return "弱相关"
    elif r_abs < 0.5:
        return "中等相关"
    elif r_abs < 0.7:
        return "较强相关"
    else:
        return "强相关"


def _cohens_d(x, y) -> float:
    import numpy as np
    n1, n2 = len(x), len(y)
    s_pooled = np.sqrt(((n1 - 1) * np.var(x, ddof=1) + (n2 - 1) * np.var(y, ddof=1)) / (n1 + n2 - 2))
    return (np.mean(x) - np.mean(y)) / s_pooled if s_pooled != 0 else 0.0


def _skewness(x):
    from scipy import stats
    return stats.skew(x)


def _kurtosis(x):
    from scipy import stats
    return stats.kurtosis(x)


# ════════════════════════════════════════════════════
# 统计方法白名单注册表
# ════════════════════════════════════════════════════

STAT_REGISTRY: dict[str, StatMethod] = {
    # ── 相关性 ──
    "pearson": StatMethod(
        name="Pearson相关系数",
        func=_pearson_r,
        category=StatCategory.CORRELATION,
        keywords=["相关", "相关性", "相关系数", "pearson", "线性相关", "关联"],
        description="检验两个连续变量之间的线性相关程度",
        assumptions=[
            "两变量均为连续变量",
            "两变量近似服从正态分布（需先做Shapiro-Wilk检验）",
            "两变量之间存在线性关系",
            "无明显异常值",
        ],
        params={"x": "数值列A", "y": "数值列B"},
        interpretation=(
            "相关系数 r = {correlation}，p = {p_value}。"
            "当 p < 0.05 时，相关性具有统计学意义。"
            "相关强度：{strength}。"
            "注意：相关 ≠ 因果！"
        ),
        code_template="""
# 先检验正态性
from scipy import stats
w_a, p_a = stats.shapiro(df['{x}'].dropna())
w_b, p_b = stats.shapiro(df['{y}'].dropna())
print(f"正态性检验 - {x}: W={{w_a:.4f}}, p={{p_a:.4f}}")
print(f"正态性检验 - {y}: W={{w_b:.4f}}, p={{p_b:.4f}}")

if p_a >= 0.05 and p_b >= 0.05:
    r, p = stats.pearsonr(df['{x}'].dropna(), df['{y}'].dropna())
    print(f"Pearson r={{r:.4f}}, p={{p:.6f}}")
else:
    rho, p = stats.spearmanr(df['{x}'].dropna(), df['{y}'].dropna())
    print(f"数据不满足正态性，改用Spearman: ρ={{rho:.4f}}, p={{p:.6f}}")
""",
    ),

    "spearman": StatMethod(
        name="Spearman秩相关系数",
        func=_spearman_rho,
        category=StatCategory.CORRELATION,
        keywords=["秩相关", "spearman", "等级相关", "单调相关", "非参数相关", "排序相关"],
        description="检验两个变量之间的单调相关关系，不要求正态分布",
        assumptions=[
            "两变量为连续或有序变量",
            "两变量之间存在单调关系",
        ],
        params={"x": "数值列A", "y": "数值列B"},
        interpretation=(
            "Spearman ρ = {correlation}，p = {p_value}。"
            "当 p < 0.05 时，单调相关性具有统计学意义。"
            "相关强度：{strength}。适用于非正态或存在异常值的数据。"
        ),
        code_template="""
from scipy import stats
rho, p = stats.spearmanr(df['{x}'].dropna(), df['{y}'].dropna())
print(f"Spearman ρ={{rho:.4f}}, p={{p:.6f}}")
""",
    ),

    # ── 差异检验 ──
    "ttest_independent": StatMethod(
        name="独立样本t检验",
        func=_ttest_independent,
        category=StatCategory.DIFFERENCE,
        keywords=["差异", "比较", "两组", "t检验", "t test", "均值差异", "对比", "组间"],
        description="比较两组独立样本的均值是否存在显著差异",
        assumptions=[
            "两组数据相互独立",
            "因变量为连续变量",
            "两组均近似服从正态分布",
            "方差齐性（可用Levene检验验证）",
        ],
        params={"x": "组A数值", "y": "组B数值"},
        interpretation=(
            "t = {statistic}，p = {p_value}，Cohen's d = {cohens_d}。"
            "当 p < 0.05 时，两组均值差异显著。"
            "效应量(Cohen's d)：<0.2=微小, 0.2-0.5=小, 0.5-0.8=中等, >0.8=大。"
        ),
        code_template="""
from scipy import stats
group_a = df[df['{group_col}'] == '{label_a}']['{value_col}'].dropna()
group_b = df[df['{group_col}'] == '{label_b}']['{value_col}'].dropna()
t_stat, p = stats.ttest_ind(group_a, group_b)
print(f"独立样本t检验: t={{t_stat:.4f}}, p={{p:.6f}}")
print(f"A组均值={{group_a.mean():.4f}}, B组均值={{group_b.mean():.4f}}")
""",
    ),

    "ttest_paired": StatMethod(
        name="配对样本t检验",
        func=_ttest_paired,
        category=StatCategory.DIFFERENCE,
        keywords=["配对", "前后", "自身对照", "重复测量", "paired"],
        description="比较同一组对象在两种条件下的均值差异",
        assumptions=["差值近似服从正态分布", "配对数据"],
        params={"x": "前测数值", "y": "后测数值"},
        interpretation=(
            "t = {statistic}，p = {p_value}。"
            "当 p < 0.05 时，前后差异显著。"
        ),
        code_template="""
from scipy import stats
t_stat, p = stats.ttest_rel(df['{x}'].dropna(), df['{y}'].dropna())
print(f"配对t检验: t={{t_stat:.4f}}, p={{p:.6f}}")
""",
    ),

    "mann_whitney": StatMethod(
        name="Mann-Whitney U检验",
        func=_mann_whitney,
        category=StatCategory.DIFFERENCE,
        keywords=["非参数差异", "Mann-Whitney", "wilcoxon秩和", "不满足正态"],
        description="两组独立样本的非参数差异检验，不要求正态分布",
        assumptions=["两组数据相互独立", "因变量至少为有序变量"],
        params={"x": "组A数值", "y": "组B数值"},
        interpretation=(
            "U = {statistic}，p = {p_value}。"
            "当 p < 0.05 时，两组分布位置差异显著。"
            "适用于数据不满足正态性假设的情况。"
        ),
        code_template="""
from scipy import stats
u_stat, p = stats.mannwhitneyu(df['{x}'].dropna(), df['{y}'].dropna(), alternative='two-sided')
print(f"Mann-Whitney U: U={{u_stat:.4f}}, p={{p:.6f}}")
""",
    ),

    "anova": StatMethod(
        name="单因素方差分析(ANOVA)",
        func=_anova_oneway,
        category=StatCategory.DIFFERENCE,
        keywords=["方差分析", "ANOVA", "多组比较", "三组", "多组差异"],
        description="比较三组及以上独立样本的均值差异",
        assumptions=["各组数据相互独立", "各组近似正态分布", "方差齐性"],
        params={"groups": "多组数值列表"},
        interpretation=(
            "F = {f_statistic}，p = {p_value}。"
            "当 p < 0.05 时，至少有一组与其他组存在显著差异。"
            "注意：ANOVA只告诉你存在差异，具体哪两组之间需要事后检验(Tukey HSD)。"
        ),
        code_template="""
from scipy import stats
groups = [df[df['{group_col}'] == label]['{value_col}'].dropna() for label in df['{group_col}'].unique()]
f_stat, p = stats.f_oneway(*groups)
print(f"ANOVA: F={{f_stat:.4f}}, p={{p:.6f}}")
""",
    ),

    "kruskal_wallis": StatMethod(
        name="Kruskal-Wallis检验",
        func=_kruskal_wallis,
        category=StatCategory.DIFFERENCE,
        keywords=["非参数方差分析", "Kruskal", "多组非参数"],
        description="多组独立样本的非参数检验，ANOVA的非参数替代",
        assumptions=["各组数据相互独立", "因变量至少为有序变量"],
        params={"groups": "多组数值列表"},
        interpretation=(
            "H = {h_statistic}，p = {p_value}。"
            "当 p < 0.05 时，至少有一组分布位置与其他组不同。"
        ),
        code_template="""
from scipy import stats
groups = [df[df['{group_col}'] == label]['{value_col}'].dropna() for label in df['{group_col}'].unique()]
h_stat, p = stats.kruskal(*groups)
print(f"Kruskal-Wallis: H={{h_stat:.4f}}, p={{p:.6f}}")
""",
    ),

    # ── 分布检验 ──
    "shapiro": StatMethod(
        name="Shapiro-Wilk正态性检验",
        func=_shapiro_wilk,
        category=StatCategory.DISTRIBUTION,
        keywords=["正态", "正态性", "分布检验", "shapiro", "是否正态", "正态分布"],
        description="检验数据是否服从正态分布（样本量≤5000）",
        assumptions=["数据为连续变量", "样本量不超过5000"],
        params={"x": "待检验数值列"},
        interpretation=(
            "W = {statistic}，p = {p_value}。"
            "当 p >= 0.05 时，数据不拒绝正态分布假设（可认为近似正态）。"
            "当 p < 0.05 时，数据显著偏离正态分布，应使用非参数方法。"
        ),
        code_template="""
from scipy import stats
w, p = stats.shapiro(df['{x}'].dropna()[:5000])
print(f"Shapiro-Wilk: W={{w:.4f}}, p={{p:.6f}}")
print("结论: " + ("近似正态分布" if p >= 0.05 else "显著偏离正态分布"))
""",
    ),

    # ── 回归 ──
    "linear_regression": StatMethod(
        name="简单线性回归",
        func=_linear_regression,
        category=StatCategory.REGRESSION,
        keywords=["回归", "预测", "线性模型", "趋势", "影响"],
        description="建立两个连续变量之间的线性回归模型",
        assumptions=["两变量存在线性关系", "残差独立且近似正态", "无明显异常值"],
        params={"x": "自变量", "y": "因变量"},
        interpretation=(
            "回归方程: y = {intercept:.4f} + {slope:.4f} × x\n"
            "R² = {r_squared}（自变量可解释因变量 {r_squared_percent}% 的变异），"
            "p = {p_value}。当 p < 0.05 时，回归关系显著。"
        ),
        code_template="""
from scipy import stats
slope, intercept, r_value, p_value, std_err = stats.linregress(df['{x}'].dropna(), df['{y}'].dropna())
print(f"回归方程: y = {{intercept:.4f}} + {{slope:.4f}} * x")
print(f"R² = {{r_value**2:.4f}}, p = {{p_value:.6f}}")
""",
    ),

    # ── 卡方 ──
    "chi_square": StatMethod(
        name="卡方独立性检验",
        func=_chi_square,
        category=StatCategory.DISTRIBUTION,
        keywords=["卡方", "列联表", "分类变量", "独立性", "chi"],
        description="检验两个分类变量之间是否独立",
        assumptions=["观测频数的期望值应≥5", "观测相互独立"],
        params={"observed": "交叉表(列联表)"},
        interpretation=(
            "χ² = {chi2}，自由度 = {degrees_of_freedom}，p = {p_value}。"
            "当 p < 0.05 时，两个分类变量不独立（存在关联）。"
        ),
        code_template="""
from scipy import stats
cross_tab = pd.crosstab(df['{col_a}'], df['{col_b}'])
chi2, p, dof, expected = stats.chi2_contingency(cross_tab)
print(f"卡方检验: χ²={{chi2:.4f}}, df={{dof}}, p={{p:.6f}}")
""",
    ),

    # ── 描述统计 ──
    "descriptive": StatMethod(
        name="描述性统计",
        func=_descriptive_stats,
        category=StatCategory.DESCRIPTIVE,
        keywords=["描述", "概况", "汇总", "基本情况", "describe", "统计量"],
        description="计算数据的基本统计量：均值、标准差、分位数、偏度、峰度",
        assumptions=["数据为数值型"],
        params={"x": "数值列"},
        interpretation=(
            "样本量 = {count}，均值 = {mean}，标准差 = {std}。\n"
            "中位数 = {median}，偏度 = {skewness}，峰度 = {kurtosis}。\n"
            "偏度>0表示右偏（长尾在右），偏度<0表示左偏。峰度>0表示比正态分布更尖峰。"
        ),
        code_template="""
print(df['{x}'].describe())
print(f"偏度={{df['{x}'].skew():.4f}}, 峰度={{df['{x}'].kurtosis():.4f}}")
""",
    ),
}


def match_stat_method(user_query: str) -> list[StatMethod]:
    """根据用户自然语言查询，匹配注册表中的统计方法"""
    query_lower = user_query.lower()
    matches = []

    for key, method in STAT_REGISTRY.items():
        score = sum(1 for kw in method.keywords if kw.lower() in query_lower)
        if score > 0:
            matches.append((score, method))

    matches.sort(key=lambda x: x[0], reverse=True)
    return [m[1] for m in matches]


def validate_method_for_data(method: StatMethod, data_info: dict) -> list[str]:
    """检查数据是否满足所选统计方法的前提条件，返回警告列表"""
    warnings = []
    col_types = data_info.get("dtypes", {})

    if method.category == StatCategory.CORRELATION:
        numeric_count = sum(1 for t in col_types.values()
                            if "float" in str(t) or "int" in str(t))
        if numeric_count < 2:
            warnings.append(f"[{method.name}] 需要至少2个数值型变量用于相关性分析")

    if "正态" in " ".join(method.assumptions):
        warnings.append(f"[{method.name}] 假设中要求正态性，请先执行Shapiro-Wilk检验验证")

    return warnings


def get_method_by_name(name: str) -> StatMethod | None:
    """通过方法名或关键词查找注册表"""
    name_lower = name.lower().strip()
    for key, method in STAT_REGISTRY.items():
        if name_lower == key or name_lower in method.keywords:
            return method
    return None
