from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

import daily_selector as d


def read_latest_inputs() -> tuple[pd.DataFrame, dict, dict, str]:
    candidates = sorted(d.OUTPUT_DIR.glob("候选股票_*.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise RuntimeError("没有找到候选股票文件，请先在收盘后运行每日AI选股")
    candidate_path = candidates[0]
    suffix = candidate_path.stem.removeprefix("候选股票_")
    metrics_path = d.MODEL_DIR / f"metrics_{suffix}.json"
    if not metrics_path.exists():
        raise RuntimeError(f"找不到对应模型指标：{metrics_path.name}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    picks = pd.read_csv(candidate_path, dtype={"股票代码": str}).rename(
        columns={
            "排名": "rank", "股票代码": "code", "股票名称": "name", "板块": "board",
            "行情日期": "date", "收盘价": "close", "模型评分": "score",
            "20日涨跌幅(%)": "ret_20_pct", "年化波动率(%)": "volatility_20_pct",
            "14日ATR(%)": "atr_14_pct", "20日平均成交额(百万元)": "amount_20_million",
            "20日平均换手率": "turnover_20",
        }
    )
    if "atr_14_pct" not in picks:
        atr_values = {}
        for code in picks["code"]:
            history = pd.read_csv(d.CACHE_DIR / f"{code}.csv", parse_dates=["date"], dtype={"code": str})
            atr_values[code] = float(d.calculate_features(history).iloc[-1]["atr_14"] * 100)
        picks["atr_14_pct"] = picks["code"].map(atr_values).round(2)

    target_path = d.OUTPUT_DIR / f"模拟持仓_{suffix}.csv"
    trades_path = d.OUTPUT_DIR / f"模拟调仓_{suffix}.csv"
    if target_path.exists():
        target = pd.read_csv(target_path, dtype={"股票代码": str}).rename(
            columns={
                "模型排名": "rank", "股票代码": "code", "股票名称": "name", "参考收盘价": "close",
                "模型评分": "score", "年化波动率(%)": "volatility_20_pct",
                "目标权重": "target_weight", "操作": "action",
            }
        )
        trades = pd.read_csv(trades_path, dtype={"股票代码": str}).rename(
            columns={
                "操作": "action", "股票代码": "code", "股票名称": "name",
                "参考价格": "reference_price", "原因": "reason",
            }
        ) if trades_path.exists() else pd.DataFrame()
        portfolio = {
            "enabled": True,
            "target": target,
            "trades": trades,
            "summary": metrics.get("portfolio_summary", {}),
        }
    else:
        portfolio = {"enabled": False, "target": pd.DataFrame(), "trades": pd.DataFrame(), "summary": {}}
    return picks, metrics, portfolio, suffix


def save_preopen_outputs(
    entry: pd.DataFrame,
    summary: pd.DataFrame,
    details: pd.DataFrame,
    metrics: dict,
) -> tuple[Path, Path, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    market_date = metrics["latest_market_date"].replace("-", "")
    entry_path = d.OUTPUT_DIR / f"盘前买入观察_{market_date}_{stamp}.csv"
    news_path = d.OUTPUT_DIR / f"盘前新闻_{market_date}_{stamp}.csv"
    report_path = d.OUTPUT_DIR / f"盘前观察报告_{market_date}_{stamp}.md"
    entry.rename(
        columns={
            "rank": "模型排名", "code": "股票代码", "name": "股票名称", "close": "参考收盘价",
            "score": "模型评分", "portfolio_action": "模拟组合操作", "target_weight": "模拟目标权重",
            "entry_lower": "条件区间下限", "entry_upper": "条件区间上限",
            "max_chase_price": "最高追价", "invalidation_price": "观察失效价",
            "entry_decision": "次日条件", "news_risk": "新闻风险", "risk_terms": "风险关键词",
            "latest_title": "最新新闻", "latest_url": "新闻链接",
        }
    ).to_csv(entry_path, index=False, encoding="utf-8-sig")
    details.rename(
        columns={
            "code": "股票代码", "name": "股票名称", "title": "新闻标题", "content": "新闻内容",
            "published_at": "发布时间", "source": "文章来源", "url": "新闻链接",
            "risk_terms": "风险关键词", "positive_terms": "正面关键词",
        }
    ).to_csv(news_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")

    gate = metrics["entry_gate"]
    rows = [
        "# 盘前新闻与条件观察报告",
        "",
        f"- 模型行情日期：{metrics['latest_market_date']}",
        f"- 盘前刷新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 模型健康闸门：{gate['status']}",
        f"- 闸门原因：{'；'.join(gate['reasons']) if gate['reasons'] else '全部检查通过'}",
        f"- 新闻股票数：{len(summary)}，新闻条数：{len(details)}",
        "",
        "## 条件观察",
        "",
        "|排名|代码|名称|组合操作|条件区间|最高追价|失效价|新闻风险|结论|",
        "|---:|---:|---|---|---:|---:|---:|---|---|",
    ]
    for row in entry.itertuples(index=False):
        rows.append(
            f"|{row.rank}|{row.code}|{row.name}|{row.portfolio_action}|"
            f"{row.entry_lower:.2f}～{row.entry_upper:.2f}|{row.max_chase_price:.2f}|"
            f"{row.invalidation_price:.2f}|{row.news_risk}|{row.entry_decision}|"
        )
    rows += [
        "",
        "## 最新新闻",
        "",
        "新闻关键词可能误判，必须打开原文核实。新闻正面词不会直接提高模型评分。",
        "",
    ]
    pick_codes = set(entry["code"].astype(str))
    selected = details[details["code"].astype(str).isin(pick_codes)].sort_values("published_at", ascending=False)
    for code, part in selected.groupby("code", sort=False):
        rows.append(f"- **{code} {part.iloc[0]['name']}**")
        for item in part.head(3).itertuples(index=False):
            title = str(item.title).replace("[", "").replace("]", "")
            published = pd.Timestamp(item.published_at).strftime("%m-%d %H:%M")
            rows.append(f"  - {published} [{title}]({item.url})（{item.source}）")
    rows += [
        "",
        "> 本报告是盘前研究观察，不构成投资建议。条件区间不是最低价预测；超过最高追价、新闻无法核实、停牌或涨跌停时应放弃。",
    ]
    report_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return entry_path, news_path, report_path


def main() -> int:
    d.ensure_dirs()
    picks, metrics, portfolio, _ = read_latest_inputs()
    gate = d.evaluate_entry_gate(metrics)
    metrics["entry_gate"] = gate
    candidates = picks[["code", "name"]].copy()
    if portfolio.get("enabled") and not portfolio["target"].empty:
        candidates = pd.concat(
            [candidates, portfolio["target"][["code", "name"]]], ignore_index=True
        ).drop_duplicates("code")
    print(f"刷新{len(candidates)}只候选/持仓股票的盘前新闻...")
    summary, details = d.fetch_news_bundle(candidates, 14, 5, "refresh")
    entry = d.build_next_day_entry_plan(picks, portfolio, summary, gate)
    entry_path, news_path, report_path = save_preopen_outputs(entry, summary, details, metrics)
    print(f"盘前买入观察：{entry_path}")
    print(f"盘前新闻：{news_path}")
    print(f"盘前报告：{report_path}")
    print(f"模型健康闸门：{gate['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
