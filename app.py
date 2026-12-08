# -*- coding: utf-8 -*-
"""
新能源车企细粒度舆情监测工具（重构版）
====================================
- 动态目标车型 & 负面率预警阈值（侧边栏可配）
- review_index 回溯原 CSV 行，自动透传「发布时间」「车型与年款」
- 双轴预警看板：负面率折线 + 样本量柱状 + 预警线 + 空档期 NaN 保护
- 多线程并发批处理（batch_size=5, workers=5, as_completed 汇总）
- 自动扫描同目录 CSV 数据源，优先 ev_reviews2.csv
"""

import os
import json
import re
import html
from concurrent.futures import ThreadPoolExecutor, as_completed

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

# ============== 内置默认 Key（带异常兜底） ==============
_DEFAULT_KEY = ""
try:
    _DEFAULT_KEY = st.secrets.get("DEEPSEEK_API_KEY", "")
except Exception:
    pass


# ============== 工具函数 ==============
def read_csv_auto(filepath_or_bytes, is_uploaded=False) -> pd.DataFrame:
    """多编码兜底读取 CSV：utf-8-sig -> utf-8 -> gbk -> gb18030"""
    encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk"]
    for enc in encodings:
        try:
            if is_uploaded:
                filepath_or_bytes.seek(0)
            df = pd.read_csv(filepath_or_bytes, encoding=enc)
            if len(df.columns) > 1:
                st.info(f"📄 CSV 已用 **{enc}** 编码成功读取")
                return df
        except (UnicodeDecodeError, UnicodeError):
            continue
        except Exception:
            continue
    raise RuntimeError("所有常见编码均无法解析该 CSV 文件")


def build_system_prompt(target_model: str) -> str:
    """动态生成系统 Prompt，硬编码的目标车型全部替换为 target_model。
    输出字段新增 review_index（整数，严格对应输入中「评论 [N]」的 N）。"""
    return f"""你是一名新能源汽车评论分析专家。请对用户提供的汽车评论进行细粒度情感抽取。

抽取维度（aspect）从以下 8 类中选择，无法归类则用"其他"：
{ASPECTS[:-1]}

情感判断（sentiment）只能是：正面 / 负面 / 中性

输出要求：
1. 每条独立的评价点输出一条 JSON 记录；
2. 每条记录必须包含 5 个字段，顺序如下：
   - review_index（整数，严格对应输入文本中 "评论 [N]" 的 N，从 1 开始，严禁缺失或改错编号）
   - aspect（维度，从上面 8 类选择）
   - sentiment（情感：正面 / 负面 / 中性）
   - issue_summary（核心问题摘要，不超过 20 字）
   - evidence_span（原句中的关键片段，尽量保留原句）
3. 只输出 JSON 数组，不要任何额外说明文字或 Markdown 代码块标记。

——— 以下 3 条为硬性规则，必须严格执行 ———

【规则 1】严格绑定评价主语。仅抽取针对目标车型（{target_model}）的评价。凡句子主语是备选车型、竞品或旧车的，一律忽略，严禁算到 {target_model} 头上。判断时看被评价的那个车，不要被对比语境带偏。

【规则 2】同维度混合情感必须拆分。同一属性维度下如果同时出现夸奖和吐槽（包括括号里藏的对比吐槽、转义词连接的正反描述），必须拆成两条独立 JSON 记录——一条正面、一条负面，evidence_span 各取对应的原句片段，严禁合并成一条或遗漏任何一方。

【规则 3】明确负面与中性的边界。只有在产品缺陷、故障、质量问题、功能缺失影响使用，或评论者直接表达不满（用词如"失望""吐槽""遗憾""减分""绷不住"等）时，标为"负面"。仅提出温和的改进期望或锦上添花建议，不涉及对现有产品的明确不满，统一标为"中性"。"""


def safe_parse_date(series: pd.Series) -> pd.Series:
    """尝试把发布时间列解析为 datetime，失败则返回全 NaT"""
    try:
        s = series.astype(str).str.strip()
        parsed = pd.to_datetime(s, format="mixed", errors="coerce")
        if parsed.notna().sum() < len(series) * 0.1:
            return pd.Series(pd.NaT, index=series.index)
        return parsed
    except Exception:
        return pd.Series(pd.NaT, index=series.index)


def _parse_batch_response(content: str) -> list[dict]:
    """把单批返回文本解析成 JSON 记录列表（宽松兜底）"""
    content = re.sub(r"^```(?:json)?|```$", "", (content or "").strip(), flags=re.MULTILINE)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # 兜底：抓取第一个 [...] 块再解析
        m = re.search(r"\[.*\]", content, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return []
        else:
            return []
    if isinstance(parsed, list):
        return [r for r in parsed if isinstance(r, dict)]
    elif isinstance(parsed, dict):
        return [parsed]
    return []


def _call_one_batch(batch_items, prompt_str, model_name, base_url, api_key):
    """线程内执行单个批次 API 调用。

    Args:
        batch_items: [(全局编号 N, 评论正文), ...]
    Returns:
        (records, meta) 其中 meta 含 usage 或 batch_error
    """
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    client = OpenAI(api_key=api_key, base_url=base_url)
    user_msg = "\n\n---\n\n".join(
        [f"评论 [{n}]:\n{text}" for n, text in batch_items]
    )
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": prompt_str},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
        )
        records = _parse_batch_response(resp.choices[0].message.content or "")
        if resp.usage:
            usage["prompt_tokens"] = resp.usage.prompt_tokens or 0
            usage["completion_tokens"] = resp.usage.completion_tokens or 0
            usage["total_tokens"] = resp.usage.total_tokens or 0
        return records, usage
    except Exception as e:
        batch_range = f"{batch_items[0][0]}~{batch_items[-1][0]}" if batch_items else "?"
        return [], {"batch_error": f"批次 {batch_range}: {e}"}


def call_llm_batch_with_threads(
    indexed_reviews, prompt_str, model_name, base_url, api_key,
):
    """多线程并发批量调用大模型。

    Args:
        indexed_reviews: [(全局编号从1开始, 评论正文), ...]
    Returns:
        (all_records, total_usage)
    """
    BATCH_SIZE = 5
    MAX_WORKERS = 5

    all_records: list[dict] = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    errors: list[str] = []
    total = len(indexed_reviews)

    progress = st.progress(0.0, text=f"准备并发调用大模型（共 {total} 条）...")

    # 切批次
    batches = [
        indexed_reviews[i : i + BATCH_SIZE]
        for i in range(0, total, BATCH_SIZE)
    ]

    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(_call_one_batch, batch, prompt_str, model_name, base_url, api_key): batch
            for batch in batches
        }
        for fut in as_completed(futures):
            records, meta = fut.result()
            all_records.extend(records)
            if "batch_error" in meta:
                errors.append(meta["batch_error"])
            else:
                for k in total_usage:
                    total_usage[k] += meta.get(k, 0)
            completed += len(futures[fut])
            progress.progress(
                min(completed / max(total, 1), 1.0),
                text=f"已处理 {completed}/{total} 条",
            )

    progress.empty()

    # 统一在主线程展示错误（避免子线程里直接调 st.error）
    if errors:
        for err in errors[:3]:
            st.error(f"❌ {err}")
        if len(errors) > 3:
            st.warning(f"⚠️ 还有 {len(errors) - 3} 个批次失败，已跳过")

    return all_records, total_usage


# ============== 会话状态初始化 ==============
for _key, _default in [
    ("extracted_df", None),
    ("token_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
    ("last_raw_results", []),
    ("df_source", None),
    ("selected_csv", ""),
]:
    if _key not in st.session_state:
        st.session_state[_key] = _default


# ============== 侧边栏 ==============
with st.sidebar:
    st.header("⚙️ 配置面板")

    st.subheader("🔑 大模型 API")
    api_key_input = st.text_input(
        "API Key", type="password",
        help="留空则自动读取内置 Key；如部署端未配置，请在此填写",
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

    st.divider()
    st.subheader("🎯 监控目标")
    target_model = st.text_input(
        "目标监控车型",
        value=st.session_state.get("target_model", "理想L6"),
        help="Prompt 规则 1 中的目标车型会被替换为此值",
    )
    warning_threshold = st.slider(
        "⚠️ 负面率预警阈值 (%)",
        min_value=10, max_value=80,
        value=st.session_state.get("warning_threshold", 30),
        help="双轴预警看板上的红色水平虚线对应的位置",
    )
    min_samples = st.slider(
        "📏 最小有效样本量门槛 (条)",
        min_value=1, max_value=20,
        value=st.session_state.get("min_samples", 5),
        help="单周期总属性数低于该值时不计入趋势线，防止 1/1=100% 假预警",
    )

    st.divider()

    api_key = api_key_input or _DEFAULT_KEY
    _using_builtin = not bool(api_key_input)
    if _using_builtin and _DEFAULT_KEY:
        st.caption("ℹ️ 当前使用内置演示 Key（单次限测 25 条）")
    elif api_key_input:
        st.caption("👤 已使用个人 Key，全量解析")

    st.divider()

    st.subheader("📁 数据源")
    upload_mode = st.radio(
        "数据来源",
        options=["读取本地 CSV", "手动上传 CSV"],
        index=0,
    )
    df_source = None
    if upload_mode == "读取本地 CSV":
        app_dir = os.path.dirname(os.path.abspath(__file__))
        csv_files = sorted(
            [f for f in os.listdir(app_dir) if f.lower().endswith(".csv")],
            key=lambda x: (
                0 if x == "ev_reviews2.csv"
                else (1 if x == "ev_reviews.csv" else 2),
                x,
            ),
        )
        if not csv_files:
            st.warning(f"⚠️ {app_dir} 下未找到任何 .csv 文件")
        else:
            selected_file = st.selectbox(
                "选择 CSV 文件",
                options=csv_files,
                index=0,  # 排序保证 ev_reviews2.csv 排最前
            )
            local_path = os.path.join(app_dir, selected_file)
            try:
                df_source = read_csv_auto(local_path, is_uploaded=False)
                st.success(f"✅ 已加载 `{selected_file}`，共 {len(df_source)} 行")
                st.session_state.df_source = df_source
                st.session_state.selected_csv = selected_file
            except Exception as e:
                st.error(f"本地文件读取失败：{e}")
    else:
        uploaded = st.file_uploader("上传 CSV 文件", type=["csv"])
        if uploaded is not None:
            try:
                df_source = read_csv_auto(uploaded, is_uploaded=True)
                st.success(f"✅ 已加载上传文件，共 {len(df_source)} 行")
                st.session_state.df_source = df_source
                st.session_state.selected_csv = uploaded.name
            except Exception as e:
                st.error(f"文件读取失败：{e}")

    # 写回 session_state
    st.session_state["api_key_input"] = api_key_input
    st.session_state["base_url"] = base_url
    st.session_state["model_name"] = model_name
    st.session_state["target_model"] = target_model
    st.session_state["warning_threshold"] = warning_threshold
    st.session_state["min_samples"] = min_samples

    st.divider()
    st.subheader("🔄 控制")
    start_btn = st.button("🚀 一键批量解析", type="primary", use_container_width=True)


# ============== 主标题 ==============
st.title("🚗 新能源车企细粒度舆情监测工具")
st.caption(
    f"基于大模型 API 的评论属性抽取、情感分析与可视化看板 "
    f"· 当前监控：**{target_model}** · 预警阈值：**{warning_threshold}%**"
)


# ============== 执行解析 ==============
if start_btn:
    if not api_key:
        st.error("❌ 未检测到 API Key，请在左侧边栏填写或配置 secrets")
    elif df_source is None:
        st.error("❌ 请先加载或上传 CSV 数据")
    else:
        # 先统一处理列名空格
        df_source.columns = df_source.columns.astype(str).str.strip()

        # 找评论正文列
        text_col = None
        for candidate in ["评论正文", "评论内容", "正文", "content", "text", "review"]:
            if candidate in df_source.columns:
                text_col = candidate
                break

        if text_col is None:
            st.error(f"❌ 未找到评论正文列，当前列为：{list(df_source.columns)}")
        else:
            # 过滤掉空评论，同时保留原 df_source 行索引
            _tmp = df_source[[text_col]].copy()
            _tmp = _tmp[
                _tmp[text_col].notna()
                & (_tmp[text_col].astype(str).str.strip() != "")
            ]

            # 内置 Key 自动限流 25 条
            MAX_DEMO = 25
            if _using_builtin and len(_tmp) > MAX_DEMO:
                _tmp = _tmp.head(MAX_DEMO)
                st.warning(
                    f"ℹ️ 内置演示 Key 限测 {MAX_DEMO} 条，已自动截取前 {MAX_DEMO} 条解析；"
                    f"如需全量解析，请在左侧填入个人 API Key。"
                )

            # indexed_reviews: [(全局编号从1开始, 评论正文), ...]
            indexed_reviews = [
                (i + 1, str(row))
                for i, row in enumerate(_tmp[text_col].tolist())
            ]
            # source_row_index[n-1] = 全局编号 N 对应的 df_source 原始行索引
            source_row_index = _tmp.index.tolist()

            st.info(
                f"使用评论列：`{text_col}`，共 **{len(indexed_reviews)}** 条，"
                f"开始并发调用大模型（batch=5, workers=5）..."
            )

            prompt_str = build_system_prompt(target_model)

            with st.spinner("大模型并发解析中，请稍候..."):
                raw_results, usage = call_llm_batch_with_threads(
                    indexed_reviews=indexed_reviews,
                    prompt_str=prompt_str,
                    model_name=model_name,
                    base_url=base_url,
                    api_key=api_key,
                )

            # ===== 解析后：根据 review_index 回溯原行，透传发布时间 & 车型与年款 =====
            # 预先在 df_source 里定位日期列和车型列
            date_col = next(
                (c for c in ["发布时间", "时间", "日期", "create_time", "date"]
                 if c in df_source.columns),
                None,
            )
            model_col = next(
                (c for c in ["车型与年款", "车型", "年款", "版本", "配置"]
                 if c in df_source.columns),
                None,
            )
            _date_series_full = (
                safe_parse_date(df_source[date_col]) if date_col else None
            )

            records = []
            for r in raw_results:
                if not isinstance(r, dict):
                    continue
                try:
                    n = int(r.get("review_index", 0))
                except (TypeError, ValueError):
                    n = 0

                # 回溯原行
                pub_date = pd.NaT
                car_model = ""
                if 1 <= n <= len(source_row_index):
                    src_idx = source_row_index[n - 1]
                    if _date_series_full is not None:
                        # series 使用 .loc / get 都可以，因为 _date_series_full index 和 df_source 一致
                        if src_idx in _date_series_full.index:
                            pub_date = _date_series_full.at[src_idx]
                    if model_col is not None and src_idx in df_source.index:
                        val = df_source.at[src_idx, model_col]
                        car_model = "" if pd.isna(val) else str(val).strip()

                records.append({
                    "发布时间": pub_date,
                    "车型与年款": car_model,
                    "review_index": n,
                    "aspect": r.get("aspect", "其他"),
                    "sentiment": r.get("sentiment", "中性"),
                    "issue_summary": r.get("issue_summary", ""),
                    "evidence_span": r.get("evidence_span", ""),
                })

            extracted = pd.DataFrame(records)
            if extracted.empty:
                st.warning("⚠️ 未解析出任何记录，可能评论过少或 API 返回为空")
            else:
                # 字段规范
                extracted["aspect"] = extracted["aspect"].apply(
                    lambda x: x if x in ASPECTS else "其他"
                )
                extracted["sentiment"] = extracted["sentiment"].apply(
                    lambda x: x if x in ["正面", "负面", "中性"] else "中性"
                )

                st.session_state.extracted_df = extracted
                st.session_state.token_usage = usage
                st.session_state.last_raw_results = raw_results
                st.session_state.source_row_index = source_row_index
                st.success(f"✅ 解析完成！共抽取 **{len(extracted)}** 条属性记录")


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

# --- 图表区布局 ---
# 只要 extracted_df 中有有效 datetime 类型的「发布时间」就渲染双列
_has_date = (
    "发布时间" in df_ext.columns
    and pd.api.types.is_datetime64_any_dtype(df_ext["发布时间"])
    and df_ext["发布时间"].notna().any()
)

if _has_date:
    chart_col1, chart_col2 = st.columns(2)
else:
    chart_col1 = st.container()

# 1. 各维度正负面数量分布柱状图（保留原样）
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
        title="",
    )
    fig_bar.update_layout(
        showlegend=True, xaxis_tickangle=-25,
        height=505, margin=dict(t=45, b=50),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# 2. 📈 负面率时序演化 · 双轴预警看板（仅当日期有效时渲染）
# —— 先拿用户控件（放在图表下方，先于图表渲染以便 streamlit rerun 立即响应）——
_freq = "按月"     # 默认占位，_has_date=False 时不会被用到
_freq_rule = "M"
_view_dim = "全部维度"
if _has_date:
    with chart_col2:
        st.subheader("📈 负面率时序演化 · 双轴预警看板")
        # 先创建 container 占位，稍后在 with 里绘制图表 → 图表会出现在副标题下方、控件上方
        right_chart_box = st.container()

        # —— 控件行（放在图表下方）——
        ctrl_c1, ctrl_c2 = st.columns([1, 1.3])
        with ctrl_c1:
            freq = st.radio(
                "聚合粒度",
                ["按月", "按周", "按天"],
                horizontal=True,
                key="freq",
                index=0,
            )
        with ctrl_c2:
            view_dim = st.selectbox(
                "查看维度",
                options=["全部维度"] + ASPECTS,
                index=0,
                key="view_dim",
            )
        _freq = freq
        _freq_rule = {"按月": "M", "按周": "W", "按天": "D"}[freq]
        _view_dim = view_dim

        # 按日期非空 + 可选维度 过滤
        work_df = df_ext.dropna(subset=["发布时间"]).copy()
        if view_dim != "全部维度":
            work_df = work_df[work_df["aspect"] == view_dim]

        with right_chart_box:
            if work_df.empty:
                st.info("当前维度 + 日期范围下没有数据")
            else:
                # —— 按周期聚合 ——
                work_df["_period"] = work_df["发布时间"].dt.to_period(_freq_rule)
                grp = work_df.groupby("_period")
                agg = pd.DataFrame({
                    "总属性数": grp.size(),
                    "负面数": grp["sentiment"].apply(lambda s: (s == "负面").sum()),
                })
                agg["负面率"] = (agg["负面数"] / agg["总属性数"] * 100).round(1)

                # —— 完整时间索引对齐（空档期补 0 / NaN）——
                full_idx = pd.period_range(
                    start=agg.index.min(), end=agg.index.max(), freq=_freq_rule,
                )
                agg = agg.reindex(full_idx)
                agg["总属性数"] = agg["总属性数"].fillna(0).astype(int)
                agg["负面数"] = agg["负面数"].fillna(0).astype(int)
                # 负面率：空档期保持 NaN（严禁补 0，避免把无数据周期误显示为 0%）

                agg_idx_ts = agg.index.to_timestamp()
                total_count = agg["总属性数"].values
                neg_count = agg["负面数"].values
                neg_rate = agg["负面率"].values.astype(float)  # NaN 自然保留

                # === 拆三条左轴轨迹 ===
                # 1) 主轨迹：有效负面率 —— 仅保留 总属性数 >= min_samples 的周期，其它 NaN
                valid_rate = neg_rate.copy()
                mask_low = total_count < min_samples
                valid_rate[mask_low] = float("nan")

                # 2) 真实预警高亮点 —— 同时满足 总属性数>=min_samples 且 负面率>=预警阈值
                warn_mask = (
                    (total_count >= min_samples)
                    & (neg_rate >= warning_threshold)
                )

                # 3) 低样本参考点 —— 仅 0<总属性数<min_samples 的周期
                low_mask = (total_count > 0) & (total_count < min_samples)

                # 为了在主折线的 hover 里直接显示当前点状态，预先算好每个周期的状态标签
                # 状态优先级：预警超标 > 低样本 > 正常
                status_arr = ["正常"] * len(agg_idx_ts)
                for i in range(len(status_arr)):
                    if warn_mask[i]:
                        status_arr[i] = "预警超标"
                    elif low_mask[i]:
                        status_arr[i] = f"低样本(<{min_samples}条)"

                fig = go.Figure()

                # —— 预警区底色带（预警阈值到 y=105，极淡暖粉，无边框）——
                fig.add_hrect(
                    y0=warning_threshold, y1=105,
                    fillcolor="rgba(244, 63, 94, 0.05)",
                    line_width=0,
                    yref="y",
                )

                # —— 右轴：背景柱状图（完整时间轴，柔和浅灰蓝）——
                fig.add_trace(
                    go.Bar(
                        x=agg_idx_ts,
                        y=total_count,
                        name="总属性数",
                        yaxis="y2",
                        marker_color="rgba(148, 163, 184, 0.28)",
                        marker_line_color="rgba(148, 163, 184, 0.45)",
                        marker_line_width=1,
                        hovertemplate=(
                            "周期: %{x|%Y-%m-%d}<br>"
                            "总属性数: %{y}<extra></extra>"
                        ),
                    )
                )

                # —— 左轴轨迹 1：有效负面率（主折线，科技蓝 connectgaps=True 连成平滑曲线）——
                # customdata 三列：负面数、总属性数、状态标签
                fig.add_trace(
                    go.Scatter(
                        x=agg_idx_ts,
                        y=valid_rate,
                        mode="lines+markers",
                        name="有效负面率",
                        connectgaps=True,
                        line=dict(color="#3B82F6", width=2),
                        marker=dict(
                            symbol="circle", size=6, color="#3B82F6",
                            line=dict(width=1.2, color="white"),
                        ),
                        customdata=list(zip(neg_count.tolist(), total_count.tolist(), status_arr)),
                        hovertemplate=(
                            "周期: %{x|%Y-%m-%d}<br>"
                            "<b>负面率: %{y}%</b><br>"
                            "负面条数: %{customdata[0]}<br>"
                            "总属性数: %{customdata[1]}<br>"
                            "状态: <b>%{customdata[2]}</b><extra></extra>"
                        ),
                    )
                )

                # —— 左轴轨迹 2：真实预警点（珊瑚红小圆点带白环，不独立 hover，统一在主折线里标状态）——
                x_warn = agg_idx_ts[warn_mask]
                y_warn = neg_rate[warn_mask]
                if len(x_warn) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=x_warn,
                            y=y_warn,
                            mode="markers",
                            name="预警超标",
                            marker=dict(
                                symbol="circle", size=8, color="#F43F5E",
                                line=dict(width=1.8, color="white"),
                            ),
                            hoverinfo="skip",  # 避免与主折线重复弹窗
                            showlegend=True,
                        )
                    )

                # —— 左轴轨迹 3：低样本参考 (<N条)，淡灰小圆点，弱化存在感 ——
                x_low = agg_idx_ts[low_mask]
                y_low = neg_rate[low_mask]
                if len(x_low) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=x_low,
                            y=y_low,
                            mode="markers",
                            name=f"低样本(<{min_samples}条)",
                            marker=dict(
                                symbol="circle", size=5,
                                color="rgba(148, 163, 184, 0.55)",
                                line=dict(color="rgba(148, 163, 184, 0.3)", width=0.6),
                            ),
                            customdata=list(zip(
                                neg_count[low_mask].tolist(),
                                total_count[low_mask].tolist(),
                            )),
                            hovertemplate=(
                                "周期: %{x|%Y-%m-%d}<br>"
                                "负面率: %{y}%<br>"
                                "负面条数: %{customdata[0]}<br>"
                                "总属性数: %{customdata[1]}<br>"
                                "<i>⚠️ 样本量不足，未触发预警</i><extra></extra>"
                            ),
                        )
                    )

                # —— 左轴预警线：细虚线 #FB7185 ——
                fig.add_hline(
                    y=warning_threshold,
                    line_dash="dash",
                    line_color="#FB7185",
                    line_width=1.5,
                    annotation_text=f"⚠️ 预警线 {warning_threshold}%",
                    annotation_position="top left",
                    annotation_font_color="#FB7185",
                    annotation_font_size=12,
                    yref="y",
                )

                _right_max = max(
                    float(agg["总属性数"].max()) * 1.2,
                    warning_threshold * 3,
                )
                fig.update_layout(
                    title="",  # 外层已有 st.subheader，避免传 None 触发 Plotly 渲染 undefined
                    xaxis_title="周期",
                    yaxis=dict(title="负面率 (%)", range=[0, 105], showgrid=True),
                    yaxis2=dict(
                        title="总属性数",
                        overlaying="y", side="right",
                        range=[0, _right_max], showgrid=False,
                    ),
                    # 图例：单行水平置顶居中，与 Plotly 工具栏、图表本体完全错开
                    legend=dict(
                        orientation="h",
                        yanchor="bottom", y=1.04,
                        xanchor="center", x=0.5,
                        font=dict(size=12),
                    ),
                    hovermode="closest",  # 单点悬停，彻底避免 x unified 导致跨日期数据串台
                    height=420,
                    margin=dict(t=55, b=45, l=45, r=45),
                )
                st.plotly_chart(fig, use_container_width=True)

st.divider()

# --- 明细表 + 原文证据溯源 ---
st.subheader("📋 抽取结果明细表")
filter_col1, filter_col2 = st.columns(2)
with filter_col1:
    aspect_filter = st.multiselect(
        "按维度筛选", options=ASPECTS, default=[], placeholder="全部维度"
    )
with filter_col2:
    sentiment_filter = st.multiselect(
        "按情感筛选", options=["正面", "负面", "中性"],
        default=[], placeholder="全部情感",
    )

view_df = df_ext.copy()
if aspect_filter:
    view_df = view_df[view_df["aspect"].isin(aspect_filter)]
if sentiment_filter:
    view_df = view_df[view_df["sentiment"].isin(sentiment_filter)]

# 调整列顺序：「发布时间 / 车型与年款」放前面
front_cols = [c for c in ["发布时间", "车型与年款", "review_index"] if c in view_df.columns]
other_cols = [c for c in view_df.columns if c not in front_cols]
view_df = view_df[front_cols + other_cols]

# 把发布时间格式化一下，显示更友好
if "发布时间" in view_df.columns:
    try:
        view_df["发布时间"] = view_df["发布时间"].dt.strftime("%Y-%m-%d")
    except Exception:
        pass

# —— 行选中明细表：reset_index(drop=True) 保证选中索引与 view_df_sorted.iloc 对齐 ——
view_df_sorted = view_df.reset_index(drop=True)
sel = st.dataframe(
    view_df_sorted,
    use_container_width=True,
    height=420,
    hide_index=False,
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "_index": st.column_config.Column("#", width="small"),
    },
)

# —— 导出当前筛选结果 CSV（放在表格正下方）——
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

# ===== 🔍 原文证据溯源卡片 =====
st.markdown("---")
st.subheader("🔍 原文证据溯源")

# 建立 review_index -> df_source 原始评论全文 的映射
_source_row_index = st.session_state.get("source_row_index", [])

def _get_original_text(review_index: int) -> str:
    """根据 review_index（从 1 开始）反查 df_source 的原始评论全文。
    内部会找评论正文列（优先「评论正文」）并做 strip。"""
    if df_source is None or not _source_row_index:
        return ""
    if not (1 <= review_index <= len(_source_row_index)):
        return ""
    src_idx = _source_row_index[review_index - 1]
    # 找评论正文列
    text_col = None
    for candidate in ["评论正文", "评论内容", "正文", "content", "text", "review"]:
        if candidate in df_source.columns:
            text_col = candidate
            break
    if text_col is None or src_idx not in df_source.index:
        return ""
    val = df_source.at[src_idx, text_col]
    return "" if pd.isna(val) else str(val).strip()

def _highlight_span(original: str, span: str) -> tuple[str, bool]:
    """在原文中定位 evidence_span 并高亮，返回 (渲染好的 HTML, 是否精确命中)。
    匹配失败时返回 (escape 后的原文, False)。内部用 try/except 兜底，永不抛异常。"""
    try:
        orig_escaped = html.escape(original)
        span_escaped = html.escape(span)

        _MARK_OPEN = (
            '<mark style="background-color:#fff3b0; padding:1px 4px; border-radius:3px; '
            'box-shadow: 0 0 0 1px #ffe082 inset;">'
        )
        _MARK_CLOSE = "</mark>"

        # 1) 完整 span 精确子串匹配 → 直接高亮
        if span and span in original:
            hit = html.escape(span)
            highlighted = orig_escaped.replace(hit, f"{_MARK_OPEN}{hit}{_MARK_CLOSE}", 1)
            return highlighted, True

        # 2) evidence_span 带省略号（... / …… / ...... 等）→ 按省略号切分，逐段高亮
        if span:
            # 用字符集匹配常见省略号形态
            ellipsis_re = re.compile(r"[\.。\u2026\ufeff]{2,}")  # ... …… ......
            parts = ellipsis_re.split(span)
            parts = [p.strip() for p in parts if p.strip()]  # 去空白、去空段
            # 只保留长度 >= 4 的片段（太短容易误匹配）
            parts = [p for p in parts if len(p) >= 4]
            if parts:
                highlighted = orig_escaped
                any_hit = False
                for part in parts:
                    if part in original:
                        hit = html.escape(part)
                        highlighted = highlighted.replace(hit, f"{_MARK_OPEN}{hit}{_MARK_CLOSE}", 1)
                        any_hit = True
                if any_hit:
                    return highlighted, True

        # 3) 归一化后再匹配：去空白和常见中英文标点
        try:
            _norm_re = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)
            norm_span = _norm_re.sub("", span or "")
            norm_orig = _norm_re.sub("", original or "")
            if norm_span and norm_span in norm_orig:
                # 归一化能命中，但精确子串找不到 —— 原样显示原文并标注降级
                return orig_escaped, False
        except re.error:
            pass  # 归一化正则本身都挂了也跳过

        # 4) 兜底：完全没匹配上
        return orig_escaped, False

    except Exception:
        # 绝对不能让 highlight 函数抛出异常
        try:
            return html.escape(original), False
        except Exception:
            return str(original or ""), False

# —— 渲染逻辑 ——
if sel is None or sel.get("selection", {}).get("rows") is None:
    st.caption(
        "💡 点击上方表格任意行，查看完整原文与高亮证据片段",
    )
else:
    sel_rows = sel["selection"]["rows"]      # list[int]，单行选中即长度 1
    if not sel_rows:
        st.caption("💡 点击上方表格任意行，查看完整原文与高亮证据片段")
    else:
        row_pos = int(sel_rows[0])           # view_df_sorted 的位置索引
        if row_pos >= len(view_df_sorted):
            st.caption("⚠️ 选中行越界，请刷新页面后重试")
        else:
            row = view_df_sorted.iloc[row_pos]
            rid = int(row.get("review_index", 0))

            # 1) 元信息卡片（四列）
            meta_c1, meta_c2, meta_c3, meta_c4 = st.columns(4)
            meta_c1.metric("📅 发布时间", str(row.get("发布时间", "—")))
            meta_c2.metric("🚗 车型", str(row.get("车型与年款", "—"))[:20])
            meta_c3.metric("🏷️ 维度", str(row.get("aspect", "—")))
            _sent = str(row.get("sentiment", "—"))
            _sent_color = {"正面": "🟢", "负面": "🔴", "中性": "⚪"}.get(_sent, "⚪")
            meta_c4.metric("💬 情感", f"{_sent_color} {_sent}")

            _summary = str(row.get("issue_summary", "")).strip()
            if _summary:
                st.markdown(
                    f"**📌 核心摘要**：{html.escape(_summary)}"
                )

            st.divider()

            # 2) 原文 + 证据高亮
            original_text = _get_original_text(rid)
            evidence_span = str(row.get("evidence_span", "")).strip()

            if not original_text:
                st.warning("⚠️ 未找到对应的原始评论全文（可能数据源已更换或解析索引失效）")
            else:
                highlighted_html, exact_hit = _highlight_span(original_text, evidence_span)

                st.markdown(
                    f'<div style="padding:14px 16px; border-radius:10px; '
                    f'background:#f8fafc; border-left:4px solid #3B82F6; '
                    f'line-height:1.8; font-size:14px; color:#1e293b;">'
                    f'{highlighted_html}</div>',
                    unsafe_allow_html=True,
                )

                if not exact_hit:
                    st.caption(
                        "💡 未精确命中原文片段，已展示完整原文（模型可能略去了标点/空格导致字符串匹配失败）"
                    )
                if evidence_span:
                    with st.expander("📋 模型输出的 evidence_span（原文片段）"):
                        st.code(evidence_span, language=None)

st.divider()
st.caption(
    f"💡 Token 统计来自 API 真实返回 · "
    f"数据源：`{st.session_state.get('selected_csv', '—')}` · "
    f"并发 batch=5, workers=5"
)
