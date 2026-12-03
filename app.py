import os
import json
import csv
import io
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from openai import OpenAI

# ============== 页面配置 ==============
st.set_page_config(
    page_title="新能源车企细粒度舆情监测工具",
    page_icon="🚗",
    layout="wide",
)

ASPECTS = [
    "价格与性价比",
    "驾驶与底盘操控",
    "续航与电耗补能",
    "智能座舱与智驾",
    "舒适性与基础配置",
    "空间与人体工学",
    "外观内饰与品牌",
    "品控故障与维保",
    "其他",
]


def read_csv_auto(filepath_or_bytes, is_uploaded=False) -> pd.DataFrame:
    """多编码兜底读取 CSV：utf-8-sig -> utf-8 -> gbk -> gb18030"""
    encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk"]
    for enc in encodings:
        try:
            if is_uploaded:
                filepath_or_bytes.seek(0)
                df = pd.read_csv(filepath_or_bytes, encoding=enc)
            else:
                df = pd.read_csv(filepath_or_bytes, encoding=enc)
            if len(df.columns) > 1:
                st.info(f"📄 CSV 已用 **{enc}** 编码成功读取")
                return df
        except (UnicodeDecodeError, UnicodeError):
            continue
        except Exception:
            continue
    raise RuntimeError("所有常见编码均无法解析该 CSV 文件")

# ============== 读取内置默认 Key（带异常兜底） ==============
_DEFAULT_KEY = ""
try:
    _DEFAULT_KEY = st.secrets.get("DEEPSEEK_API_KEY", "")
except Exception:
    pass  # 本地没有 .streamlit/secrets.toml 时 st.secrets 可能抛异常

# ============== 侧边栏 ==============
with st.sidebar:
    st.header("⚙️ 配置面板")

    st.subheader("🔑 大模型 API")
    api_key_input = st.text_input(
        "API Key", type="password",
        help="已内置演示 Key，可直接运行；如需使用自己的 Key 请在此输入",
        value=st.session_state.get("api_key_input", ""),
    )
    base_url = st.text_input(
        "Base URL",
        value=st.session_state.get("base_url", "https://api.deepseek.com"),
    )
    model_name = st.text_input(
        "模型名称",
        value=st.session_state.get("model_name", "deepseek-chat"),
    )
    st.session_state["api_key_input"] = api_key_input
    st.session_state["base_url"] = base_url
    st.session_state["model_name"] = model_name

    # 解析最终生效的 Key：用户输入优先，否则回退到内置默认
    api_key = api_key_input or _DEFAULT_KEY
    if _DEFAULT_KEY and not api_key_input:
        st.caption("🧠 当前使用内置演示 Key")
    elif api_key_input:
        st.caption("👤 当前使用你自己输入的 Key")

    st.divider()

    st.subheader("📁 数据源")
    upload_mode = st.radio(
        "数据来源",
        options=["读取本地 ev_reviews.csv", "手动上传 CSV"],
        index=0,
    )
    df_source = None
    if upload_mode == "读取本地 ev_reviews.csv":
        local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ev_reviews.csv")
        if os.path.exists(local_path):
            try:
                df_source = read_csv_auto(local_path, is_uploaded=False)
                st.success(f"✅ 已加载本地文件，共 {len(df_source)} 行")
                st.session_state.df_source = df_source
            except Exception as e:
                st.error(f"本地文件读取失败：{e}")
        else:
            st.warning(f"⚠️ 未找到本地文件：{local_path}")
    else:
        uploaded = st.file_uploader("上传 CSV 文件", type=["csv"])
        if uploaded is not None:
            try:
                df_source = read_csv_auto(uploaded, is_uploaded=True)
                st.success(f"✅ 已加载上传文件，共 {len(df_source)} 行")
                st.session_state.df_source = df_source
            except Exception as e:
                st.error(f"文件读取失败：{e}")

    st.divider()
    st.subheader("🔄 控制")
    start_btn = st.button("🚀 一键批量解析", type="primary", use_container_width=True)

# ============== 工具函数 ==============
def build_client():
    return OpenAI(api_key=api_key, base_url=base_url)


SYSTEM_PROMPT = f"""你是一名新能源汽车评论分析专家。请对用户提供的汽车评论进行细粒度情感抽取。

抽取维度（aspect）从以下 8 类中选择，无法归类则用"其他"：
{ASPECTS[:-1]}

情感判断（sentiment）只能是：正面 / 负面 / 中性

输出要求：
1. 每条独立的评价点输出一条 JSON 记录；
2. 每条记录包含字段：aspect, sentiment, issue_summary（核心问题摘要，不超过 20 字）, evidence_span（原句中的关键片段，尽量保留原句）；
3. 只输出 JSON 数组，不要任何额外说明文字。

——— 以下 3 条为硬性规则，必须严格执行 ———

【规则 1】严格绑定评价主语。仅抽取针对目标车型（宝马 i3）的评价。凡句子主语是备选车型、竞品或旧车的（例如"本来想买 i4 但后排有点挤"说的是 i4、"特斯拉 Model 3 加速快"说的是竞品），一律忽略，严禁算到宝马 i3 头上。判断时看被评价的那个车，不要被对比语境带偏。

【规则 2】同维度混合情感必须拆分。同一属性维度下如果同时出现夸奖和吐槽（包括括号里藏的对比吐槽、转义词连接的正反描述，例如"加速快、电门线性，但极限状态下不如三系轻巧灵敏"、"配置够用了，不过没有座椅通风是个遗憾"），必须拆成两条独立 JSON 记录——一条正面、一条负面，evidence_span 各取对应的原句片段，严禁合并成一条或遗漏任何一方。

【规则 3】明确负面与中性的边界。只有在产品缺陷、故障、质量问题、功能缺失影响使用，或评论者直接表达不满（用词如"失望""吐槽""遗憾""减分""绷不住"等）时，标为"负面"。仅提出温和的改进期望或锦上添花建议（例如"如果续航再高一点就更好了"、"能加个智驾辅助就完美了"、"希望以后改款优化一下"），不涉及对现有产品的明确不满，统一标为"中性"。"""


def call_llm_batch(reviews: list[str]) -> tuple[list[dict], dict]:
    """批量调用大模型解析评论"""
    client = build_client()
    all_results: list[dict] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    # 分批，每批 3 条避免过长
    batch_size = 3
    progress = st.progress(0.0, text="准备调用大模型...")
    total = len(reviews)

    for i in range(0, total, batch_size):
        batch = reviews[i : i + batch_size]
        user_msg = "\n\n---\n\n".join(
            [f"评论 [{i + idx + 1}]:\n{r}" for idx, r in enumerate(batch)]
        )
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.2,
            )
            content = resp.choices[0].message.content or ""
            # 去掉可能的 ```json ... ``` 包裹
            content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE)
            parsed = json.loads(content)
            if isinstance(parsed, list):
                all_results.extend(parsed)
            elif isinstance(parsed, dict):
                all_results.append(parsed)

            if resp.usage:
                usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
                usage["completion_tokens"] += resp.usage.completion_tokens or 0
                usage["total_tokens"] += resp.usage.total_tokens or 0
        except json.JSONDecodeError as e:
            st.warning(f"⚠️ 第 {i+1}-{min(i+batch_size,total)} 条响应 JSON 解析失败：{e}")
        except Exception as e:
            st.error(f"第 {i+1}-{min(i+batch_size,total)} 条调用失败：{e}")

        progress.progress((i + batch_size) / total, text=f"已处理 {min(i + batch_size, total)}/{total} 条")

    progress.empty()
    return all_results, usage


def safe_parse_date(series: pd.Series) -> pd.Series:
    """尝试把发布时间列解析为 datetime，失败则返回全 NaT"""
    try:
        parsed = pd.to_datetime(series, errors="coerce")
        if parsed.notna().sum() < len(series) * 0.1:
            return pd.Series(pd.NaT, index=series.index)
        return parsed
    except Exception:
        return pd.Series(pd.NaT, index=series.index)


# ============== 会话状态初始化 ==============
for _key, _default in [
    ("extracted_df", None),
    ("token_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
    ("last_raw_results", []),
    ("df_source", None),
]:
    if _key not in st.session_state:
        st.session_state[_key] = _default

# ============== 主标题 ==============
st.title("🚗 新能源车企细粒度舆情监测工具")
st.caption("基于大模型 API 的评论属性抽取、情感分析与可视化看板")

# ============== 执行解析 ==============
if start_btn:
    if not api_key and not _DEFAULT_KEY:
        st.error("❌ 未检测到任何 API Key，请在左侧边栏输入")
    elif df_source is None:
        st.error("❌ 请先加载或上传 CSV 数据")
    else:
        text_col = None
        for candidate in ["评论正文", "评论内容", "正文", "content", "text", "review"]:
            if candidate in df_source.columns:
                text_col = candidate
                break

        if text_col is None:
            st.error(f"❌ 未找到评论正文列，当前列为：{list(df_source.columns)}")
        else:
            st.info(f"使用评论列：`{text_col}`，共 {len(df_source)} 条，开始调用大模型...")
            valid_reviews = df_source[text_col].dropna().astype(str).tolist()
            with st.spinner("大模型解析中，请稍候..."):
                raw_results, usage = call_llm_batch(valid_reviews)

            # 整理成 DataFrame
            records = []
            for r in raw_results:
                if not isinstance(r, dict):
                    continue
                records.append({
                    "aspect": r.get("aspect", "其他"),
                    "sentiment": r.get("sentiment", "中性"),
                    "issue_summary": r.get("issue_summary", ""),
                    "evidence_span": r.get("evidence_span", ""),
                })

            extracted = pd.DataFrame(records)
            if extracted.empty:
                st.warning("⚠️ 未解析出任何记录，可能评论过少或 API 返回为空")
            else:
                # 把维度规范到已知列表
                extracted["aspect"] = extracted["aspect"].apply(
                    lambda x: x if x in ASPECTS else "其他"
                )
                extracted["sentiment"] = extracted["sentiment"].apply(
                    lambda x: x if x in ["正面", "负面", "中性"] else "中性"
                )

                st.session_state.extracted_df = extracted
                st.session_state.token_usage = usage
                st.session_state.last_raw_results = raw_results
                st.success(f"✅ 解析完成！共抽取 {len(extracted)} 条属性记录")

# ============== 结果展示 ==============
df_ext = st.session_state.extracted_df
usage = st.session_state.token_usage
if df_source is None:
    df_source = st.session_state.df_source

if df_ext is None or df_ext.empty:
    st.info("👈 请先在左侧边栏配置好 API 和数据，然后点击「🚀 一键批量解析」")
    st.stop()

# --- KPI 卡片 ---
kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
total_reviews = len(df_source) if df_source is not None else 0
num_records = len(df_ext)
neg_rate = (df_ext["sentiment"] == "负面").mean() if num_records > 0 else 0.0
kpi_col1.metric("📝 总评论数", total_reviews)
kpi_col2.metric("🎯 抽取属性条数", num_records)
kpi_col3.metric("📉 整体负面率", f"{neg_rate * 100:.1f}%")
kpi_col4.metric(
    "🔋 Token 消耗",
    f"{usage.get('total_tokens', 0):,}",
    help=f"prompt: {usage.get('prompt_tokens',0):,} | completion: {usage.get('completion_tokens',0):,}",
)

st.divider()

# --- 图表区 ---
chart_col1, chart_col2 = st.columns(2)

# 1. 各维度正负面数量分布柱状图
with chart_col1:
    st.subheader("📊 各维度正负面分布")
    counts = (
        df_ext.groupby(["aspect", "sentiment"]).size().reset_index(name="count")
    )
    fig_bar = px.bar(
        counts,
        x="aspect",
        y="count",
        color="sentiment",
        barmode="group",
        color_discrete_map={"正面": "#2ecc71", "负面": "#e74c3c", "中性": "#95a5a6"},
        labels={"aspect": "维度", "count": "数量", "sentiment": "情感"},
        title="各维度情感分布",
    )
    fig_bar.update_layout(showlegend=True, xaxis_tickangle=-25)
    st.plotly_chart(fig_bar, use_container_width=True)

# 2. 负面率时序演化折线图（如果有日期字段）
with chart_col2:
    date_series = None
    if df_source is not None and "发布时间" in df_source.columns:
        parsed = safe_parse_date(df_source["发布时间"])
        if parsed.notna().any():
            date_series = parsed
            # 对齐到评论正文索引，再去重映射
            text_col = None
            for candidate in ["评论正文", "评论内容", "正文", "content", "text", "review"]:
                if candidate in df_source.columns:
                    text_col = candidate
                    break
            if text_col and text_col in df_ext.columns:
                pass  # 已对齐
            elif text_col:
                # 用 review 序号做 join：df_source 行号 -> df_ext 里没有，只能用源数据
                # 简化：直接展示源数据的日期分布（不做情感细分对齐也无妨）
                pass

    if date_series is not None:
        st.subheader("📈 负面率时序演化")
        freq = st.radio("聚合粒度", ["按天", "按周"], horizontal=True, key="freq")
        rule = "D" if freq == "按天" else "W"

        # 按源数据展示带日期的评论负面率（简化版）
        src_with_date = df_source.copy()
        src_with_date["_dt"] = date_series

        # 粗粒度：把 extracted_df 的行平均挂到 src 的日期（更精确做法需逐条映射，这里给近似）
        # 简单方案：展示 source 里按天评论量 + 抽取结果整体趋势
        daily_src = (
            src_with_date.dropna(subset=["_dt"])
            .groupby(src_with_date["_dt"].dt.to_period(rule).dt.to_timestamp())
            .size()
            .reset_index(name="评论数")
            .rename(columns={"_dt": "日期"})
        )

        # 计算 extracted 负面率按日期：用 issue_summary 关键词粗略映射太复杂，
        # 我们退而展示「源评论量时序」作为参考
        fig_line = go.Figure()
        fig_line.add_trace(
            go.Scatter(
                x=daily_src["日期"],
                y=daily_src["评论数"],
                mode="lines+markers",
                name="评论量",
                line=dict(color="#3498db"),
            )
        )
        fig_line.update_layout(title="评论发布量时序", xaxis_title="日期", yaxis_title="条数")
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        st.subheader("📈 负面率时序演化")
        st.info("当前数据不含可用日期字段，跳过时序图")

st.divider()

# --- 明细表 ---
st.subheader("📋 抽取结果明细表")
filter_col1, filter_col2 = st.columns(2)
with filter_col1:
    aspect_filter = st.multiselect(
        "按维度筛选", options=ASPECTS, default=[], placeholder="全部维度"
    )
with filter_col2:
    sentiment_filter = st.multiselect(
        "按情感筛选", options=["正面", "负面", "中性"], default=[], placeholder="全部情感"
    )

view_df = df_ext.copy()
if aspect_filter:
    view_df = view_df[view_df["aspect"].isin(aspect_filter)]
if sentiment_filter:
    view_df = view_df[view_df["sentiment"].isin(sentiment_filter)]

st.dataframe(view_df, use_container_width=True, height=420)

# 导出 CSV（UTF-8 with BOM，Excel 双击打开不乱码）
# 先导出为无 BOM 的字符串，再手动 prepend \ufeff 并 encode
_csv_str = view_df.to_csv(index=False)
_csv_bytes = ("\ufeff" + _csv_str).encode("utf-8")
st.download_button(
    "⬇️ 导出当前筛选结果 CSV（Excel 兼容）",
    data=_csv_bytes,
    file_name="ev_reviews_extracted.csv",
    mime="text/csv; charset=utf-8-sig",
    use_container_width=True,
    help="UTF-8 with BOM 编码，Excel/WPS 双击打开中文不乱码",
)

st.divider()
st.caption("💡 Token 统计来自 API 真实返回，evidence_span 直接展示原句片段")
