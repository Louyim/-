"""JM1 的 21 个静态度量特征：中文名、分组与说明。"""

FEATURE_INFO = {
    "loc": ("代码行数", "规模度量", "模块的代码总行数（McCabe 统计口径）"),
    "lOCode": ("纯代码行数", "规模度量", "只含代码的行数（Halstead 统计口径）"),
    "lOComment": ("注释行数", "规模度量", "只含注释的行数"),
    "lOBlank": ("空行数", "规模度量", "空白行数"),
    "locCodeAndComment": ("代码注释混合行", "规模度量", "同一行既有代码又有注释的行数"),
    "v(g)": ("圈复杂度", "McCabe 复杂度", "独立执行路径的数量，越大越难测全"),
    "ev(g)": ("基本复杂度", "McCabe 复杂度", "非结构化程度，越大越难维护"),
    "iv(g)": ("设计复杂度", "McCabe 复杂度", "与其他模块调用关系的复杂程度"),
    "branchCount": ("分支数", "McCabe 复杂度", "if/switch 等分支语句的数量"),
    "uniq_Op": ("不同运算符数", "Halstead 基础度量", "出现过的不同运算符种类数"),
    "uniq_Opnd": ("不同操作数数", "Halstead 基础度量", "出现过的不同变量/常量种类数"),
    "total_Op": ("运算符总数", "Halstead 基础度量", "运算符出现的总次数"),
    "total_Opnd": ("操作数总数", "Halstead 基础度量", "操作数出现的总次数"),
    "n": ("程序长度", "Halstead 派生度量", "运算符总数 + 操作数总数"),
    "v": ("程序容量", "Halstead 派生度量", "实现该模块所需的信息量（比特）"),
    "l": ("程序级别", "Halstead 派生度量", "抽象程度，越小说明实现越繁琐"),
    "d": ("实现难度", "Halstead 派生度量", "编写和理解这段代码的难度"),
    "i": ("智能含量", "Halstead 派生度量", "与实现方式无关的算法信息量"),
    "e": ("编程工作量", "Halstead 派生度量", "编写该模块所需的脑力工作量"),
    "b": ("估计缺陷数", "Halstead 派生度量", "Halstead 公式估算的缺陷数"),
    "t": ("编程时间", "Halstead 派生度量", "按工作量估算的编程时间（秒）"),
}

# 这些特征是数值越小风险越高，其余都是越大风险越高
LOWER_IS_RISKIER = {"l"}

GROUP_ORDER = ["规模度量", "McCabe 复杂度", "Halstead 基础度量", "Halstead 派生度量"]


def cn_name(feature: str) -> str:
    return FEATURE_INFO.get(feature, (feature,))[0]


def grouped(features: list) -> list:
    """按分组返回 [(组名, [(特征, 中文名, 说明), ...]), ...]，用于表单渲染。"""
    groups = {g: [] for g in GROUP_ORDER}
    for f in features:
        name, group, desc = FEATURE_INFO[f]
        groups[group].append((f, name, desc))
    return [(g, items) for g, items in groups.items() if items]
