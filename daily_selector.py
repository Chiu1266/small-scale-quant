from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from pathlib import Path

import akshare as ak
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / "data" / "daily_cache"
OUTPUT_DIR = PROJECT_ROOT / "daily_reports"
MODEL_DIR = PROJECT_ROOT / "models"
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "daily_snapshots"
NEWS_CACHE_DIR = PROJECT_ROOT / "data" / "news_cache"
STATE_DIR = PROJECT_ROOT / "state"
PAPER_PORTFOLIO_FILE = STATE_DIR / "paper_portfolio.json"
CSI300_STATE_FILE = CACHE_DIR / "universe_000300.csv"
ALL_A_STATE_FILE = CACHE_DIR / "universe_all_a_spot.csv"
MIN_HISTORY_ROWS = 260
SYSTEM_VERSION = "4.0"

SEVERE_NEWS_TERMS = (
    "立案", "退市", "风险警示", "债务逾期", "违约", "破产", "被执行人", "资金占用",
    "财务造假", "重大违法", "安全事故", "暂停上市", "终止上市",
)
CAUTION_NEWS_TERMS = (
    "处罚", "监管函", "问询函", "诉讼", "仲裁", "冻结", "减持", "亏损", "预亏",
    "业绩下降", "商誉减值", "终止", "下修", "辞职", "风险提示",
)
POSITIVE_NEWS_TERMS = (
    "增持", "回购", "中标", "预增", "扭亏", "获批", "签订合同", "业绩增长", "分红",
)


RETURN_WINDOWS = (1, 2, 3, 5, 10, 20, 40, 60, 120)
MA_WINDOWS = (3, 5, 10, 20, 30, 60, 120)
VOLATILITY_WINDOWS = (5, 10, 20, 40, 60, 120)
POSITION_WINDOWS = (5, 10, 20, 60, 120)
TURNOVER_WINDOWS = (5, 10, 20, 60)
RSI_WINDOWS = (6, 14, 24)
RANGE_WINDOWS = (5, 10, 20, 60)

# Alpha158 思路的多周期价量因子。全部因子只使用当日及以前数据，避免未来信息泄漏。
RAW_FEATURES = (
    [f"ret_{window}" for window in RETURN_WINDOWS]
    + ["log_ret_1", "intraday_return", "overnight_gap", "close_location", "amplitude"]
    + [f"ma_gap_{window}" for window in MA_WINDOWS]
    + [f"volatility_{window}" for window in VOLATILITY_WINDOWS]
    + [f"downside_vol_{window}" for window in (10, 20, 60)]
    + [f"skew_{window}" for window in (20, 60)]
    + [f"kurt_{window}" for window in (20, 60)]
    + ["volume_ratio_5_20", "volume_ratio_10_60", "amount_ratio_5_20", "amount_ratio_10_60"]
    + [f"turnover_{window}" for window in TURNOVER_WINDOWS]
    + ["turnover_ratio_5_20"]
    + [f"rsi_{window}" for window in RSI_WINDOWS]
    + [f"price_position_{window}" for window in POSITION_WINDOWS]
    + [f"range_{window}" for window in RANGE_WINDOWS]
    + ["atr_14", "drawdown_20", "drawdown_60", "price_volume_corr_20", "price_volume_corr_60"]
    + ["momentum_accel_5_20", "momentum_accel_20_60"]
)
MODEL_FEATURES = [f"{name}_rank" for name in RAW_FEATURES]
SUPPORTED_MODELS = ("lightgbm", "catboost", "xgboost")


@dataclass(frozen=True)
class Stock:
    code: str
    name: str
    symbol: str = ""
    spot_amount: float = 0.0

    @property
    def market_code(self) -> str:
        if self.symbol:
            return self.symbol.lower()
        if self.code.startswith(("5", "6", "9")):
            return f"sh{self.code}"
        return f"sz{self.code}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="全A股流动性股票池多模型融合每日候选筛选")
    parser.add_argument("--top-k", type=int, default=10, help="输出候选数量，默认 10")
    parser.add_argument("--years", type=int, default=4, help="首次下载历史年数，默认 4")
    parser.add_argument("--workers", type=int, default=8, help="并发下载数，默认 8")
    parser.add_argument(
        "--universe", choices=["all-a", "csi300"], default="all-a",
        help="股票池：all-a=全A股流动性池（默认），csi300=沪深300",
    )
    parser.add_argument(
        "--prefilter-amount-million", type=float, default=50.0,
        help="全A股预筛的当日最低成交额（百万元），默认 50",
    )
    parser.add_argument(
        "--prefilter-limit", type=int, default=1200,
        help="全A股预筛按当日成交额保留数量，默认 1200；0表示不限制",
    )
    parser.add_argument(
        "--min-average-amount-million", type=float, default=100.0,
        help="20日平均成交额最低值（百万元），默认 100",
    )
    parser.add_argument(
        "--allowed-boards", type=str, default="主板",
        help="允许板块，逗号分隔；默认仅主板，例如：主板,创业板",
    )
    parser.add_argument("--min-price", type=float, default=5.0, help="最低收盘价，默认 5 元")
    parser.add_argument("--max-price", type=float, default=100.0, help="最高收盘价，默认 100 元")
    parser.add_argument(
        "--models", type=str, default=",".join(SUPPORTED_MODELS),
        help="参与融合的模型，逗号分隔；默认 lightgbm,catboost,xgboost",
    )
    parser.add_argument("--cv-folds", type=int, default=3, help="滚动验证折数，默认 3")
    parser.add_argument("--cv-days", type=int, default=40, help="每折验证交易日数，默认 40")
    parser.add_argument(
        "--max-train-rows", type=int, default=400000,
        help="每次训练最多抽取的样本行数，默认 400000；0表示不限制",
    )
    parser.add_argument(
        "--transaction-cost", type=float, default=0.002,
        help="滚动模拟每次完整换手的双边成本，默认 0.002（0.2%%）",
    )
    parser.add_argument(
        "--snapshot-mode", choices=["auto", "refresh"], default="auto",
        help="auto=同一自然日复用锁定快照（默认）；refresh=明确刷新当天快照",
    )
    parser.add_argument(
        "--allow-intraday", action="store_true",
        help="允许交易日16:30前获取盘中快照，仅用于测试；默认禁止",
    )
    parser.add_argument("--portfolio-size", type=int, default=20, help="模拟组合目标持股数，默认20")
    parser.add_argument("--max-replacements", type=int, default=3, help="每天最多主动替换数量，默认3")
    parser.add_argument(
        "--max-position-weight", type=float, default=0.08,
        help="模拟组合单只股票最大权重，默认0.08（8%%）",
    )
    parser.add_argument(
        "--portfolio-mode", choices=["update", "preview", "off"], default="update",
        help="update=更新模拟持仓（默认），preview=只预览，off=关闭组合管理",
    )
    parser.add_argument("--news-lookback-days", type=int, default=14, help="新闻回看自然日数，默认14")
    parser.add_argument("--news-workers", type=int, default=5, help="新闻并发抓取数，默认5")
    parser.add_argument(
        "--news-mode", choices=["auto", "refresh", "off"], default="auto",
        help="auto=复用当日新闻缓存（默认），refresh=刷新，off=关闭新闻",
    )
    parser.add_argument("--max-stocks", type=int, default=0, help="仅测试前 N 只，0 表示使用完整预筛股票池")
    parser.add_argument("--force-full", action="store_true", help="忽略缓存并重新下载全部历史")
    return parser.parse_args()


def ensure_dirs() -> None:
    for path in (CACHE_DIR, OUTPUT_DIR, MODEL_DIR, SNAPSHOT_DIR, NEWS_CACHE_DIR, STATE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def fetch_csi300_universe() -> tuple[list[Stock], str, str]:
    try:
        frame = ak.index_stock_cons_csindex(symbol="000300")
        if frame.empty:
            raise RuntimeError("中证指数接口返回空数据")
        code_col, name_col, date_col = "成分券代码", "成分券名称", "日期"
        frame[code_col] = frame[code_col].astype(str).str.zfill(6)
        frame[[code_col, name_col, date_col]].to_csv(CSI300_STATE_FILE, index=False, encoding="utf-8-sig")
    except Exception as exc:
        if not CSI300_STATE_FILE.exists():
            raise RuntimeError(f"无法获取沪深300成分且没有本地缓存：{exc}") from exc
        print(f"[提示] 成分接口暂不可用，使用本地缓存：{exc}")
        frame = pd.read_csv(CSI300_STATE_FILE, dtype={"成分券代码": str})
        code_col, name_col, date_col = "成分券代码", "成分券名称", "日期"
        frame[code_col] = frame[code_col].str.zfill(6)

    universe_date = str(pd.to_datetime(frame[date_col]).max().date())
    stocks = [Stock(row[code_col], str(row[name_col])) for _, row in frame.drop_duplicates(code_col).iterrows()]
    stocks.sort(key=lambda item: item.code)
    return stocks, universe_date, "沪深300"


def fetch_all_a_universe(
    prefilter_amount_million: float,
    prefilter_limit: int,
    snapshot_mode: str,
    allow_intraday: bool,
) -> tuple[list[Stock], str, str, dict]:
    snapshot_file = SNAPSHOT_DIR / f"all_a_{date.today().strftime('%Y%m%d')}.csv"
    snapshot_meta_file = snapshot_file.with_suffix(".json")
    reused = snapshot_mode == "auto" and snapshot_file.exists()
    source = "locked-daily-snapshot" if reused else "live"
    if reused:
        frame = pd.read_csv(snapshot_file, dtype={"代码": str})
        snapshot_time = datetime.fromtimestamp(snapshot_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"[快照] 复用今日锁定股票池：{snapshot_file.name}")
    else:
        now = datetime.now()
        if now.weekday() < 5 and now.time() < clock_time(16, 30) and not allow_intraday:
            raise RuntimeError(
                "当前仍可能处于交易时段。为避免锁定盘中数据，请在交易日16:30后运行；"
                "仅测试时可显式添加 --allow-intraday。"
            )
        try:
            frame = ak.stock_zh_a_spot()
            if frame.empty:
                raise RuntimeError("新浪全A股接口返回空数据")
            required = {"代码", "名称", "最新价", "成交额", "时间戳"}
            if not required.issubset(frame.columns):
                raise RuntimeError(f"全A股接口字段不完整：{sorted(required - set(frame.columns))}")
            frame.to_csv(ALL_A_STATE_FILE, index=False, encoding="utf-8-sig")
            frame.to_csv(snapshot_file, index=False, encoding="utf-8-sig")
            snapshot_time = f"{date.today().isoformat()} {frame['时间戳'].astype(str).max()}"
            snapshot_meta_file.write_text(
                json.dumps(
                    {"created_at": datetime.now().isoformat(timespec="seconds"), "source": "akshare.stock_zh_a_spot"},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[快照] 已锁定今日股票池：{snapshot_file.name}")
        except Exception as exc:
            if not ALL_A_STATE_FILE.exists():
                raise RuntimeError(f"无法获取全A股行情且没有本地缓存：{exc}") from exc
            print(f"[提示] 全A股接口暂不可用，使用最近本地快照：{exc}")
            frame = pd.read_csv(ALL_A_STATE_FILE, dtype={"代码": str})
            snapshot_time = datetime.fromtimestamp(ALL_A_STATE_FILE.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            source = "fallback-cache"
            frame.to_csv(snapshot_file, index=False, encoding="utf-8-sig")

    frame = frame.copy()
    frame["symbol"] = frame["代码"].astype(str).str.lower()
    frame["code"] = frame["symbol"].str[-6:]
    frame["name"] = frame["名称"].astype(str).str.strip()
    frame["price"] = pd.to_numeric(frame["最新价"], errors="coerce")
    frame["spot_amount"] = pd.to_numeric(frame["成交额"], errors="coerce")
    allowed_prefix = frame["symbol"].str.startswith(("sh", "sz", "bj"))
    clean_name = ~frame["name"].str.upper().str.contains(r"ST|退|^N|^C", regex=True)
    liquid_today = frame["spot_amount"] >= prefilter_amount_million * 1_000_000
    frame = frame[allowed_prefix & clean_name & (frame["price"] > 0) & liquid_today]
    frame = frame.drop_duplicates("symbol").sort_values("spot_amount", ascending=False)
    if prefilter_limit > 0:
        frame = frame.head(prefilter_limit)
    stocks = [
        Stock(str(row.code).zfill(6), row.name, row.symbol, float(row.spot_amount))
        for row in frame[["code", "name", "symbol", "spot_amount"]].itertuples(index=False)
    ]
    if not stocks:
        raise RuntimeError("全A股流动性预筛后没有股票")
    snapshot_hash = hashlib.sha256(snapshot_file.read_bytes()).hexdigest()[:16] if snapshot_file.exists() else "fallback"
    snapshot_info = {
        "mode": snapshot_mode,
        "reused": reused,
        "source": source,
        "file": str(snapshot_file if snapshot_file.exists() else ALL_A_STATE_FILE),
        "hash": snapshot_hash,
    }
    return stocks, snapshot_time, "全A股流动性股票池", snapshot_info


def normalize_history(frame: pd.DataFrame, stock: Stock) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    rename = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "换手率": "turnover",
    }
    result = frame.rename(columns=rename).copy()
    required = ["date", "open", "close", "high", "low", "volume"]
    missing = [column for column in required if column not in result.columns]
    if missing:
        raise ValueError(f"{stock.code} 行情缺少字段：{missing}")
    if "amount" not in result:
        result["amount"] = np.nan
    if "turnover" not in result:
        result["turnover"] = np.nan
    result = result[["date", "open", "close", "high", "low", "volume", "amount", "turnover"]]
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    for column in result.columns.drop("date"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["code"] = stock.code
    result["name"] = stock.name
    result["market"] = stock.market_code[:2]
    return result.dropna(subset=["date", "close"]).drop_duplicates("date").sort_values("date")


def fetch_from_tencent(stock: Stock, start: str, end: str) -> pd.DataFrame:
    return normalize_history(
        ak.stock_zh_a_hist_tx(
            symbol=stock.market_code,
            start_date=start,
            end_date=end,
            adjust="qfq",
            timeout=20,
        ),
        stock,
    )


def fetch_from_sina(stock: Stock, start: str, end: str) -> pd.DataFrame:
    return normalize_history(
        ak.stock_zh_a_daily(
            symbol=stock.market_code,
            start_date=start,
            end_date=end,
            adjust="qfq",
        ),
        stock,
    )


def download_one(stock: Stock, full_start: date, end_date: date, force_full: bool) -> tuple[str, bool, str]:
    cache_file = CACHE_DIR / f"{stock.code}.csv"
    existing = pd.DataFrame()
    start_date = full_start
    if cache_file.exists() and not force_full:
        try:
            existing = pd.read_csv(cache_file, parse_dates=["date"], dtype={"code": str})
            if not existing.empty:
                last_date = pd.to_datetime(existing["date"]).max().date()
                if last_date >= end_date:
                    return stock.code, True, "cache"
                start_date = max(full_start, last_date - timedelta(days=200))
        except Exception:
            existing = pd.DataFrame()
            start_date = full_start

    start_text, end_text = start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")
    errors: list[str] = []
    fresh = pd.DataFrame()
    for source_name, source in (("Tencent", fetch_from_tencent), ("Sina", fetch_from_sina)):
        for attempt in range(3):
            try:
                fresh = source(stock, start_text, end_text)
                if not fresh.empty:
                    break
                raise RuntimeError("空数据")
            except Exception as exc:
                errors.append(f"{source_name}:{type(exc).__name__}")
                time.sleep(0.6 * (attempt + 1))
        if not fresh.empty:
            break

    if fresh.empty:
        if not existing.empty:
            return stock.code, True, "stale-cache"
        return stock.code, False, "/".join(errors[-4:])

    combined = pd.concat([existing, fresh], ignore_index=True) if not existing.empty else fresh
    combined["code"] = combined["code"].astype(str).str.zfill(6)
    combined["name"] = stock.name
    combined["market"] = stock.market_code[:2]
    combined = combined.drop_duplicates("date", keep="last").sort_values("date")
    combined.to_csv(cache_file, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    return stock.code, True, "download"


def update_histories(stocks: list[Stock], years: int, workers: int, force_full: bool) -> tuple[list[Stock], list[str]]:
    today = date.today()
    full_start = date(today.year - years, 1, 1)
    ok_codes: set[str] = set()
    failures: list[str] = []
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(download_one, stock, full_start, today, force_full): stock
            for stock in stocks
        }
        for future in concurrent.futures.as_completed(futures):
            stock = futures[future]
            completed += 1
            try:
                code, ok, status = future.result()
            except Exception as exc:
                code, ok, status = stock.code, False, f"{type(exc).__name__}:{exc}"
            if ok:
                ok_codes.add(code)
            else:
                failures.append(f"{stock.code} {stock.name}: {status}")
            if completed % 25 == 0 or completed == len(stocks):
                print(f"行情进度：{completed}/{len(stocks)}，成功 {len(ok_codes)}，失败 {len(failures)}")
    return [stock for stock in stocks if stock.code in ok_codes], failures


def calculate_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("date").copy()
    close = frame["close"].replace(0, np.nan)
    returns = close.pct_change(fill_method=None)
    previous_close = close.shift(1)
    for window in RETURN_WINDOWS:
        frame[f"ret_{window}"] = close.pct_change(window, fill_method=None)
    frame["log_ret_1"] = np.log(close / previous_close)
    frame["intraday_return"] = frame["close"] / frame["open"].replace(0, np.nan) - 1
    frame["overnight_gap"] = frame["open"] / previous_close - 1
    daily_range = (frame["high"] - frame["low"]).replace(0, np.nan)
    frame["close_location"] = (frame["close"] - frame["low"]) / daily_range - 0.5
    frame["amplitude"] = daily_range / previous_close
    for window in MA_WINDOWS:
        frame[f"ma_gap_{window}"] = close / close.rolling(window).mean() - 1
    for window in VOLATILITY_WINDOWS:
        frame[f"volatility_{window}"] = returns.rolling(window).std()
    negative_returns = returns.where(returns < 0, 0.0)
    for window in (10, 20, 60):
        frame[f"downside_vol_{window}"] = negative_returns.rolling(window).std()
    for window in (20, 60):
        frame[f"skew_{window}"] = returns.rolling(window).skew()
        frame[f"kurt_{window}"] = returns.rolling(window).kurt()
    volume_ma_5 = frame["volume"].rolling(5).mean()
    volume_ma_10 = frame["volume"].rolling(10).mean()
    volume_ma_20 = frame["volume"].rolling(20).mean()
    volume_ma_60 = frame["volume"].rolling(60).mean()
    amount_ma_5 = frame["amount"].rolling(5).mean()
    amount_ma_10 = frame["amount"].rolling(10).mean()
    amount_ma_20 = frame["amount"].rolling(20).mean()
    amount_ma_60 = frame["amount"].rolling(60).mean()
    frame["volume_ratio_5_20"] = volume_ma_5 / volume_ma_20
    frame["volume_ratio_10_60"] = volume_ma_10 / volume_ma_60
    frame["amount_ratio_5_20"] = amount_ma_5 / amount_ma_20
    frame["amount_ratio_10_60"] = amount_ma_10 / amount_ma_60
    for window in TURNOVER_WINDOWS:
        frame[f"turnover_{window}"] = frame["turnover"].rolling(window).mean()
    frame["turnover_ratio_5_20"] = frame["turnover_5"] / frame["turnover_20"].replace(0, np.nan)
    delta = close.diff()
    for window in RSI_WINDOWS:
        gain = delta.clip(lower=0).rolling(window).mean()
        loss = -delta.clip(upper=0).rolling(window).mean()
        rs = gain / loss.replace(0, np.nan)
        frame[f"rsi_{window}"] = 100 - 100 / (1 + rs)
    for window in POSITION_WINDOWS:
        rolling_high = frame["high"].rolling(window).max()
        rolling_low = frame["low"].rolling(window).min()
        frame[f"price_position_{window}"] = (close - rolling_low) / (rolling_high - rolling_low).replace(0, np.nan)
    for window in RANGE_WINDOWS:
        rolling_high = frame["high"].rolling(window).max()
        rolling_low = frame["low"].rolling(window).min()
        frame[f"range_{window}"] = rolling_high / rolling_low.replace(0, np.nan) - 1
    true_range = pd.concat(
        [frame["high"] - frame["low"], (frame["high"] - previous_close).abs(), (frame["low"] - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    frame["atr_14"] = true_range.rolling(14).mean() / close
    for window in (20, 60):
        frame[f"drawdown_{window}"] = close / close.rolling(window).max() - 1
        frame[f"price_volume_corr_{window}"] = returns.rolling(window).corr(
            frame["volume"].pct_change(fill_method=None)
        )
    frame["momentum_accel_5_20"] = frame["ret_5"] - frame["ret_20"] / 4
    frame["momentum_accel_20_60"] = frame["ret_20"] - frame["ret_60"] / 3
    frame["future_return_5"] = close.shift(-5) / close - 1
    frame["amount_20"] = amount_ma_20
    return frame


def build_panel(stocks: list[Stock]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for stock in stocks:
        cache_file = CACHE_DIR / f"{stock.code}.csv"
        try:
            raw = pd.read_csv(cache_file, parse_dates=["date"], dtype={"code": str})
            if len(raw) >= MIN_HISTORY_ROWS:
                frames.append(calculate_features(raw))
        except Exception as exc:
            print(f"[跳过] {stock.code} 特征计算失败：{exc}")
    if not frames:
        raise RuntimeError("没有足够行情数据用于训练")
    panel = pd.concat(frames, ignore_index=True)
    panel["code"] = panel["code"].astype(str).str.zfill(6)
    panel = panel.replace([np.inf, -np.inf], np.nan)
    for feature in RAW_FEATURES:
        panel[f"{feature}_rank"] = panel.groupby("date")[feature].rank(pct=True)
    panel["label"] = panel.groupby("date")["future_return_5"].rank(pct=True) - 0.5
    return panel


def mean_daily_rank_ic(frame: pd.DataFrame) -> float:
    values = daily_rank_ic_series(frame)
    return float(values.mean())


def daily_rank_ic_series(frame: pd.DataFrame) -> pd.Series:
    return frame.groupby("date", group_keys=False).apply(
        lambda part: part["prediction"].corr(part["label"], method="spearman"),
        include_groups=False,
    ).dropna()


def create_model(name: str, iterations: int | None = None, early_stopping: bool = True):
    rounds = int(iterations or 500)
    if name == "lightgbm":
        return lgb.LGBMRegressor(
            objective="regression",
            n_estimators=rounds,
            learning_rate=0.035,
            num_leaves=31,
            max_depth=-1,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.2,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=8,
            verbosity=-1,
        )
    if name == "catboost":
        return CatBoostRegressor(
            iterations=rounds,
            learning_rate=0.04,
            depth=7,
            loss_function="RMSE",
            random_seed=42,
            thread_count=8,
            l2_leaf_reg=5.0,
            random_strength=0.5,
            verbose=False,
            allow_writing_files=False,
            od_type="Iter" if early_stopping else None,
            od_wait=40 if early_stopping else None,
        )
    if name == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=rounds,
            learning_rate=0.04,
            max_depth=7,
            min_child_weight=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.2,
            reg_lambda=2.0,
            tree_method="hist",
            random_state=42,
            n_jobs=8,
            early_stopping_rounds=40 if early_stopping else None,
        )
    raise ValueError(f"不支持的模型：{name}")


def fit_model(
    name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame | None = None,
    iterations: int | None = None,
):
    model = create_model(name, iterations=iterations, early_stopping=valid is not None)
    if valid is None:
        model.fit(train[MODEL_FEATURES], train["label"])
    elif name == "lightgbm":
        model.fit(
            train[MODEL_FEATURES],
            train["label"],
            eval_X=valid[MODEL_FEATURES],
            eval_y=valid["label"],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
    elif name == "catboost":
        model.fit(
            train[MODEL_FEATURES],
            train["label"],
            eval_set=(valid[MODEL_FEATURES], valid["label"]),
            use_best_model=True,
        )
    else:
        model.fit(
            train[MODEL_FEATURES],
            train["label"],
            eval_set=[(valid[MODEL_FEATURES], valid["label"])],
            verbose=False,
        )
    return model


def best_iteration(model, name: str) -> int:
    if name == "lightgbm":
        return int(model.best_iteration_ or model.n_estimators)
    if name == "catboost":
        value = model.get_best_iteration()
        return int(value + 1 if value is not None and value >= 0 else model.get_params()["iterations"])
    value = getattr(model, "best_iteration", None)
    return int(value + 1 if value is not None else model.n_estimators)


def rolling_splits(dates: np.ndarray, folds: int, valid_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if folds < 1 or valid_days < 10:
        raise ValueError("滚动验证要求 cv_folds >= 1 且 cv_days >= 10")
    first_start = len(dates) - folds * valid_days
    if first_start < 180:
        raise RuntimeError(
            f"有效交易日不足以进行滚动验证：总计{len(dates)}日，需要至少{180 + folds * valid_days}日"
        )
    result = []
    for fold in range(folds):
        start_index = first_start + fold * valid_days
        end_index = start_index + valid_days - 1
        result.append((pd.Timestamp(dates[start_index]), pd.Timestamp(dates[end_index])))
    return result


def cap_training_rows(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame
    return frame.sample(n=max_rows, random_state=42).sort_values(["date", "code"])


def dynamic_model_weights(
    fold_metrics: list[dict],
    model_names: list[str],
    before_fold: int | None = None,
) -> dict[str, float]:
    history = [
        item for item in fold_metrics
        if before_fold is None or int(item["fold"]) < before_fold
    ]
    if not history:
        return {name: 1.0 / len(model_names) for name in model_names}
    scores = {}
    for name in model_names:
        values = [float(item["rank_ic"]) for item in history if item["model"] == name]
        scores[name] = max(float(np.mean(values)), 0.0) if values else 0.0
    total = sum(scores.values())
    if total <= 0:
        return {name: 1.0 / len(model_names) for name in model_names}
    # 20%等权收缩，避免某次验证偶然值导致权重过度集中。
    equal = 1.0 / len(model_names)
    return {name: 0.8 * scores[name] / total + 0.2 * equal for name in model_names}


def filter_tradable(
    frame: pd.DataFrame,
    min_average_amount_million: float,
    allowed_boards: list[str],
    min_price: float,
    max_price: float,
) -> pd.DataFrame:
    result = frame.copy()
    result = result[~result["name"].astype(str).str.upper().str.contains(r"ST|退", regex=True)]
    result = result[
        (result["close"] > 0)
        & (result["amount_20"].fillna(0) >= min_average_amount_million * 1_000_000)
        & (result["volume"].fillna(0) > 0)
    ]
    result["board"] = np.select(
        [
            result["market"].eq("bj"),
            result["code"].str.startswith(("688", "689")),
            result["code"].str.startswith(("300", "301")),
        ],
        ["北交所", "科创板", "创业板"],
        default="主板",
    )
    return result[
        result["board"].isin(allowed_boards)
        & result["close"].between(min_price, max_price, inclusive="both")
    ]


def rolling_topk_backtest(frame: pd.DataFrame, top_k: int, transaction_cost: float) -> dict:
    dates = sorted(pd.to_datetime(frame["date"].unique()))[::5]
    period_returns: list[float] = []
    gross_returns: list[float] = []
    benchmark_returns: list[float] = []
    turnovers: list[float] = []
    previous: set[str] = set()
    for current_date in dates:
        day = frame[frame["date"] == current_date].nlargest(top_k, "prediction")
        if day.empty:
            continue
        holdings = set(day["code"].astype(str))
        turnover = 1.0 if not previous else 1.0 - len(holdings & previous) / max(len(holdings), 1)
        gross = float(day["future_return_5"].mean())
        benchmark = float(frame[frame["date"] == current_date]["future_return_5"].mean())
        period_returns.append(gross - turnover * transaction_cost)
        gross_returns.append(gross)
        benchmark_returns.append(benchmark)
        turnovers.append(turnover)
        previous = holdings
    if not period_returns:
        return {}
    returns = pd.Series(period_returns, dtype=float)
    equity = (1 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1
    periods_per_year = 252 / 5
    annualized_return = float(equity.iloc[-1] ** (periods_per_year / len(returns)) - 1) if equity.iloc[-1] > 0 else -1.0
    sharpe = float(returns.mean() / returns.std(ddof=1) * math.sqrt(periods_per_year)) if returns.std(ddof=1) > 0 else 0.0
    excess = returns - pd.Series(benchmark_returns, dtype=float)
    information_ratio = (
        float(excess.mean() / excess.std(ddof=1) * math.sqrt(periods_per_year))
        if excess.std(ddof=1) > 0 else 0.0
    )
    return {
        "periods": int(len(returns)),
        "gross_5d_return": float(np.mean(gross_returns)),
        "net_5d_return": float(returns.mean()),
        "benchmark_5d_return": float(np.mean(benchmark_returns)),
        "excess_5d_return": float(excess.mean()),
        "annualized_return": annualized_return,
        "sharpe": sharpe,
        "information_ratio": information_ratio,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((returns > 0).mean()),
        "average_turnover": float(np.mean(turnovers)),
        "transaction_cost": float(transaction_cost),
    }


def evaluate_entry_gate(metrics: dict) -> dict:
    reasons: list[str] = []
    backtest = metrics.get("backtest", {})
    if float(metrics.get("validation_rank_ic", 0.0)) < 0.02:
        reasons.append("滚动验证Rank IC低于0.02")
    if int(backtest.get("periods", 0)) < 12:
        reasons.append("非重叠样本外持有期少于12期")
    if float(backtest.get("excess_5d_return", 0.0)) <= 0:
        reasons.append("扣成本平均5日超额收益不为正")
    if float(backtest.get("information_ratio", 0.0)) <= 0:
        reasons.append("样本外信息比率不为正")
    return {
        "passed": not reasons,
        "status": "允许生成条件观察" if not reasons else "暂停新增模拟买入",
        "reasons": reasons,
        "thresholds": {
            "validation_rank_ic": 0.02,
            "minimum_periods": 12,
            "positive_excess_return": True,
            "positive_information_ratio": True,
        },
    }


def train_and_select(
    panel: pd.DataFrame,
    top_k: int,
    min_average_amount_million: float,
    allowed_boards: list[str],
    min_price: float,
    max_price: float,
    model_names: list[str],
    cv_folds: int,
    cv_days: int,
    transaction_cost: float,
    max_train_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    usable = panel.dropna(subset=MODEL_FEATURES + ["label"]).copy()
    dates = np.sort(usable["date"].unique())
    splits = rolling_splits(dates, cv_folds, cv_days)
    fold_predictions: list[pd.DataFrame] = []
    fold_metrics: list[dict] = []
    fold_ensemble_weights: list[dict] = []
    iteration_history: dict[str, list[int]] = {name: [] for name in model_names}
    for fold_number, (valid_start, valid_end) in enumerate(splits, start=1):
        train_all = usable[usable["date"] < valid_start]
        train = cap_training_rows(train_all, max_train_rows)
        valid = usable[(usable["date"] >= valid_start) & (usable["date"] <= valid_end)]
        if len(train) < 10000 or len(valid) < 1000:
            raise RuntimeError(f"第{fold_number}折样本不足：train={len(train)}, valid={len(valid)}")
        print(
            f"  滚动验证 {fold_number}/{len(splits)}：{valid_start.date()}～{valid_end.date()}，"
            f"训练{len(train):,}行（可用{len(train_all):,}行），验证{len(valid):,}行"
        )
        fold_frame = filter_tradable(
            valid,
            min_average_amount_million,
            allowed_boards,
            min_price,
            max_price,
        )
        keep_columns = [
            "date", "code", "name", "market", "close", "volume", "amount_20", "board",
            "label", "future_return_5",
        ]
        fold_output = fold_frame[keep_columns].copy()
        for name in model_names:
            print(f"    训练 {name}...")
            model = fit_model(name, train, valid)
            prediction = model.predict(fold_frame[MODEL_FEATURES])
            fold_output[f"prediction_{name}"] = prediction
            iteration_history[name].append(best_iteration(model, name))
            eval_frame = fold_output[["date", "label"]].copy()
            eval_frame["prediction"] = prediction
            fold_metrics.append(
                {
                    "fold": fold_number,
                    "model": name,
                    "valid_start": valid_start.strftime("%Y-%m-%d"),
                    "valid_end": valid_end.strftime("%Y-%m-%d"),
                    "rank_ic": float(mean_daily_rank_ic(eval_frame)),
                    "best_iteration": iteration_history[name][-1],
                }
            )
        current_weights = dynamic_model_weights(fold_metrics, model_names, before_fold=fold_number)
        fold_output["prediction"] = 0.0
        for name in model_names:
            ranked = fold_output.groupby("date")[f"prediction_{name}"].rank(pct=True)
            fold_output["prediction"] += ranked * current_weights[name]
        fold_ensemble_weights.append({"fold": fold_number, "weights": current_weights})
        fold_predictions.append(fold_output)

    oof = pd.concat(fold_predictions, ignore_index=True)
    # 当日预测权重只使用已经结束的滚动验证结果。
    weights = dynamic_model_weights(fold_metrics, model_names)
    ic_series = daily_rank_ic_series(oof)
    rank_ic = float(ic_series.mean())
    rank_icir = float(ic_series.mean() / ic_series.std(ddof=1)) if ic_series.std(ddof=1) > 0 else 0.0
    model_rank_ic = {}
    for name in model_names:
        evaluated = oof[["date", "label"]].copy()
        evaluated["prediction"] = oof[f"prediction_{name}"]
        model_rank_ic[name] = float(mean_daily_rank_ic(evaluated))
    backtest = rolling_topk_backtest(oof, top_k, transaction_cost)

    final_iterations = {
        name: max(20, int(round(float(np.median(iteration_history[name]))))) for name in model_names
    }
    final_models = {}
    final_train = cap_training_rows(usable, max_train_rows)
    print(f"  从{len(usable):,}个有标签样本中使用{len(final_train):,}行训练最终模型...")
    for name in model_names:
        print(f"    最终训练 {name}（{final_iterations[name]}轮）...")
        final_models[name] = fit_model(name, final_train, iterations=final_iterations[name])

    latest_by_stock = panel.dropna(subset=MODEL_FEATURES).sort_values("date").groupby("code").tail(1).copy()
    latest_market_date = pd.Timestamp(latest_by_stock["date"].max())
    # 当日没有行情的股票可能处于停牌或数据更新失败状态，不进入候选名单。
    latest_by_stock = latest_by_stock[latest_by_stock["date"] == latest_market_date]
    latest_by_stock = filter_tradable(
        latest_by_stock,
        min_average_amount_million,
        allowed_boards,
        min_price,
        max_price,
    )
    if latest_by_stock.empty:
        raise RuntimeError(
            f"板块和股价过滤后没有股票：allowed_boards={allowed_boards}, price={min_price}-{max_price}"
        )
    latest_by_stock["prediction"] = 0.0
    for name, model in final_models.items():
        raw_prediction = model.predict(latest_by_stock[MODEL_FEATURES])
        latest_by_stock[f"prediction_{name}"] = raw_prediction
        latest_by_stock["prediction"] += pd.Series(raw_prediction, index=latest_by_stock.index).rank(pct=True) * weights[name]
    latest_by_stock["score"] = latest_by_stock["prediction"].rank(pct=True) * 100
    ranked = latest_by_stock.sort_values("prediction", ascending=False).copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    ranked["date"] = pd.to_datetime(ranked["date"]).dt.strftime("%Y-%m-%d")
    ranked["close"] = ranked["close"].round(2)
    ranked["score"] = ranked["score"].round(2)
    ranked["ret_20_pct"] = (ranked["ret_20"] * 100).round(2)
    ranked["volatility_20_pct"] = (ranked["volatility_20"] * math.sqrt(252) * 100).round(2)
    ranked["atr_14_pct"] = (ranked["atr_14"] * 100).round(2)
    ranked["amount_20_million"] = (ranked["amount_20"] / 1_000_000).round(2)
    columns = [
        "rank", "code", "name", "board", "date", "close", "score", "ret_20_pct",
        "volatility_20_pct", "atr_14_pct", "amount_20_million", "turnover_20",
    ]
    metrics = {
        "latest_market_date": latest_market_date.strftime("%Y-%m-%d"),
        "train_rows": int(len(final_train)),
        "available_label_rows": int(len(usable)),
        "max_train_rows": int(max_train_rows),
        "valid_rows": int(len(oof)),
        "valid_start": splits[0][0].strftime("%Y-%m-%d"),
        "valid_end": splits[-1][1].strftime("%Y-%m-%d"),
        "validation_rank_ic": rank_ic,
        "validation_rank_icir": rank_icir,
        "model_rank_ic": model_rank_ic,
        "ensemble_weights": weights,
        "fold_ensemble_weights": fold_ensemble_weights,
        "ensemble_method": "prior-fold-rank-ic-dynamic-with-20pct-equal-shrinkage",
        "best_iterations": final_iterations,
        "fold_metrics": fold_metrics,
        "cv_folds": int(cv_folds),
        "cv_days": int(cv_days),
        "feature_count": int(len(MODEL_FEATURES)),
        "models": model_names,
        "backtest": backtest,
        "eligible_stocks": int(len(latest_by_stock)),
        "allowed_boards": allowed_boards,
        "min_price": float(min_price),
        "max_price": float(max_price),
    }
    picks = ranked.head(top_k).copy()
    bundle = {"models": final_models, "weights": weights, "features": MODEL_FEATURES}
    return picks[columns], ranked[columns], metrics, bundle


def capped_inverse_volatility_weights(
    volatility: pd.Series,
    max_weight: float,
    target_total: float = 1.0,
) -> np.ndarray:
    values = pd.to_numeric(volatility, errors="coerce").fillna(volatility.median()).clip(lower=5.0)
    raw = 1.0 / values.to_numpy(dtype=float)
    count = len(raw)
    if count == 0:
        return np.array([], dtype=float)
    if max_weight * count < target_total - 1e-9:
        raise ValueError(f"单股权重上限{max_weight:.2%}无法容纳目标仓位{target_total:.2%}")
    weights = np.zeros(count, dtype=float)
    active = np.ones(count, dtype=bool)
    remaining = float(target_total)
    while active.any():
        proposal = raw[active] / raw[active].sum() * remaining
        over = proposal > max_weight
        active_indices = np.flatnonzero(active)
        if not over.any():
            weights[active_indices] = proposal
            break
        capped_indices = active_indices[over]
        weights[capped_indices] = max_weight
        active[capped_indices] = False
        remaining = target_total - weights.sum()
    return weights


def dataframe_records(frame: pd.DataFrame) -> list[dict]:
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def normalize_news_frame(frame: pd.DataFrame, code: str, name: str) -> pd.DataFrame:
    columns = ["新闻标题", "新闻内容", "发布时间", "文章来源", "新闻链接"]
    if frame is None or frame.empty or not set(columns).issubset(frame.columns):
        return pd.DataFrame(columns=["code", "name", "title", "content", "published_at", "source", "url"])
    result = frame[columns].rename(
        columns={
            "新闻标题": "title", "新闻内容": "content", "发布时间": "published_at",
            "文章来源": "source", "新闻链接": "url",
        }
    ).copy()
    result.insert(0, "name", name)
    result.insert(0, "code", str(code).zfill(6))
    result["published_at"] = pd.to_datetime(result["published_at"], errors="coerce")
    for column in ("title", "content", "source", "url"):
        result[column] = result[column].fillna("").astype(str).str.strip()
    return result.dropna(subset=["published_at"]).drop_duplicates(["title", "published_at", "url"])


def news_terms(text: str, terms: tuple[str, ...]) -> list[str]:
    return [term for term in terms if term in text]


def analyze_stock_news(frame: pd.DataFrame, code: str, name: str, status: str) -> tuple[dict, pd.DataFrame]:
    if frame.empty:
        risk_level = "未检查" if status == "off" else "未知" if status.startswith("error") else "无近期新闻"
        return {
            "code": code, "name": name, "news_count": 0, "news_risk": risk_level,
            "risk_terms": "", "positive_terms": "", "latest_news_time": "",
            "latest_title": "", "latest_url": "", "news_status": status,
        }, frame
    details = frame.sort_values("published_at", ascending=False).copy()
    severe_terms: set[str] = set()
    caution_terms: set[str] = set()
    positive_terms: set[str] = set()
    detail_risks = []
    detail_positives = []
    for row in details.itertuples(index=False):
        text = f"{row.title} {row.content}"
        severe = news_terms(text, SEVERE_NEWS_TERMS)
        caution = news_terms(text, CAUTION_NEWS_TERMS)
        positive = news_terms(text, POSITIVE_NEWS_TERMS)
        severe_terms.update(severe)
        caution_terms.update(caution)
        positive_terms.update(positive)
        detail_risks.append("、".join(severe + caution))
        detail_positives.append("、".join(positive))
    details["risk_terms"] = detail_risks
    details["positive_terms"] = detail_positives
    if severe_terms or len(caution_terms) >= 2:
        risk_level = "高风险复核"
    elif caution_terms:
        risk_level = "谨慎复核"
    else:
        risk_level = "未发现关键词风险"
    latest = details.iloc[0]
    return {
        "code": code,
        "name": name,
        "news_count": int(len(details)),
        "news_risk": risk_level,
        "risk_terms": "、".join(sorted(severe_terms | caution_terms)),
        "positive_terms": "、".join(sorted(positive_terms)),
        "latest_news_time": pd.Timestamp(latest["published_at"]).strftime("%Y-%m-%d %H:%M:%S"),
        "latest_title": str(latest["title"]),
        "latest_url": str(latest["url"]),
        "news_status": status,
    }, details


def fetch_news_bundle(
    candidates: pd.DataFrame,
    lookback_days: int,
    workers: int,
    mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique = candidates[["code", "name"]].copy()
    unique["code"] = unique["code"].astype(str).str.zfill(6)
    unique = unique.drop_duplicates("code")
    if mode == "off":
        summaries = [analyze_stock_news(pd.DataFrame(), row.code, row.name, "off")[0] for row in unique.itertuples(index=False)]
        return pd.DataFrame(summaries), pd.DataFrame()
    cache_dir = NEWS_CACHE_DIR / date.today().strftime("%Y%m%d")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=lookback_days)
    end_time = pd.Timestamp.now() + pd.Timedelta(minutes=5)

    def load_one(code: str, name: str) -> tuple[dict, pd.DataFrame]:
        cache_file = cache_dir / f"{code}.csv"
        status = "cache"
        frame = pd.DataFrame()
        if mode == "auto" and cache_file.exists():
            try:
                frame = pd.read_csv(cache_file, parse_dates=["published_at"], dtype={"code": str})
            except Exception:
                frame = pd.DataFrame()
        if frame.empty:
            try:
                raw = ak.stock_news_em(symbol=code)
                frame = normalize_news_frame(raw, code, name)
                frame.to_csv(cache_file, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")
                status = "live"
            except Exception as exc:
                status = f"error:{type(exc).__name__}"
                if cache_file.exists():
                    try:
                        frame = pd.read_csv(cache_file, parse_dates=["published_at"], dtype={"code": str})
                        status = "stale-cache"
                    except Exception:
                        frame = pd.DataFrame()
        if not frame.empty:
            frame["published_at"] = pd.to_datetime(frame["published_at"], errors="coerce")
            frame = frame[(frame["published_at"] >= cutoff) & (frame["published_at"] <= end_time)].copy()
        return analyze_stock_news(frame, code, name, status)

    summaries: list[dict] = []
    detail_frames: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(load_one, row.code, row.name): row.code
            for row in unique.itertuples(index=False)
        }
        for future in concurrent.futures.as_completed(futures):
            code = futures[future]
            try:
                summary, details = future.result()
            except Exception as exc:
                summary = {
                    "code": code, "name": "", "news_count": 0, "news_risk": "未知",
                    "risk_terms": "", "positive_terms": "", "latest_news_time": "",
                    "latest_title": "", "latest_url": "", "news_status": f"error:{type(exc).__name__}",
                }
                details = pd.DataFrame()
            summaries.append(summary)
            if not details.empty:
                detail_frames.append(details)
    summary_frame = pd.DataFrame(summaries).sort_values("code") if summaries else pd.DataFrame()
    details_frame = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    return summary_frame, details_frame


def build_next_day_entry_plan(
    picks: pd.DataFrame,
    portfolio: dict,
    news_summary: pd.DataFrame,
    entry_gate: dict,
) -> pd.DataFrame:
    plan = picks.copy()
    if not news_summary.empty:
        plan = plan.merge(news_summary, on=["code", "name"], how="left")
    else:
        plan["news_risk"] = "未检查"
        plan["risk_terms"] = ""
        plan["latest_title"] = ""
        plan["latest_url"] = ""
    action_map = {}
    weight_map = {}
    if portfolio.get("enabled") and not portfolio["target"].empty:
        action_map = portfolio["target"].set_index("code")["action"].to_dict()
        weight_map = portfolio["target"].set_index("code")["target_weight"].to_dict()
    plan["portfolio_action"] = plan["code"].map(action_map).fillna("等待调仓额度")
    plan["target_weight"] = plan["code"].map(weight_map)
    atr_fraction = (pd.to_numeric(plan["atr_14_pct"], errors="coerce") / 100).fillna(0.03).clip(0.01, 0.08)
    close = pd.to_numeric(plan["close"], errors="coerce")
    plan["entry_lower"] = (close * (1 - np.minimum(0.025, 0.35 * atr_fraction))).round(2)
    plan["entry_upper"] = (close * (1 + np.minimum(0.012, 0.20 * atr_fraction))).round(2)
    plan["max_chase_price"] = (close * (1 + np.minimum(0.020, 0.35 * atr_fraction))).round(2)
    plan["invalidation_price"] = (close * (1 - np.minimum(0.060, 1.20 * atr_fraction))).round(2)

    def decide(row) -> str:
        if not entry_gate.get("passed", False):
            return "暂停新增买入：模型健康闸门未通过"
        if row.get("news_risk") in ("高风险复核", "未知", "未检查"):
            return "跳过，先完成人工新闻核实"
        if row.get("portfolio_action") == "等待调仓额度":
            return "仅观察，当前不在模拟目标持仓"
        if row.get("portfolio_action") == "继续持有":
            return "已有模拟仓位，不重复追买"
        if row.get("news_risk") == "谨慎复核":
            return "谨慎；核实新闻后才考虑区间限价"
        return "进入区间后分批限价；高于最高追价则放弃"

    plan["entry_decision"] = plan.apply(decide, axis=1)
    columns = [
        "rank", "code", "name", "close", "score", "portfolio_action", "target_weight",
        "entry_lower", "entry_upper", "max_chase_price", "invalidation_price", "entry_decision",
        "news_risk", "risk_terms", "latest_title", "latest_url",
    ]
    return plan[columns]


def build_paper_portfolio(
    ranked: pd.DataFrame,
    market_date: str,
    portfolio_size: int,
    max_replacements: int,
    max_position_weight: float,
    mode: str,
    allow_new_buys: bool = True,
) -> dict:
    if mode == "off":
        return {"enabled": False, "target": pd.DataFrame(), "trades": pd.DataFrame(), "summary": {}}
    previous_state: dict = {}
    if PAPER_PORTFOLIO_FILE.exists():
        try:
            previous_state = json.loads(PAPER_PORTFOLIO_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[提示] 模拟持仓状态无法读取，将重新初始化：{exc}")
    if previous_state.get("market_date") == market_date and previous_state.get("target"):
        print("[组合] 同一行情日复用已锁定的模拟持仓方案")
        return {
            "enabled": True,
            "target": pd.DataFrame(previous_state.get("target", [])),
            "trades": pd.DataFrame(previous_state.get("trades", [])),
            "summary": previous_state.get("summary", {}),
            "reused": True,
        }

    eligible = ranked.copy()
    eligible["code"] = eligible["code"].astype(str).str.zfill(6)
    by_code = eligible.set_index("code", drop=False)
    previous_records = previous_state.get("target", [])
    previous_codes = [str(item.get("code", "")).zfill(6) for item in previous_records]
    previous_by_code = {str(item.get("code", "")).zfill(6): item for item in previous_records}
    ranked_codes = eligible["code"].tolist()
    ideal_codes = ranked_codes[:portfolio_size]

    mandatory_sells = [code for code in previous_codes if code not in by_code.index]
    valid_previous = [code for code in previous_codes if code in by_code.index]
    if len(valid_previous) > portfolio_size:
        overflow = sorted(valid_previous, key=lambda code: int(by_code.loc[code, "rank"]), reverse=True)[: len(valid_previous) - portfolio_size]
        mandatory_sells.extend(overflow)
        valid_previous = [code for code in valid_previous if code not in overflow]
    optional_candidates = sorted(
        [code for code in valid_previous if code not in ideal_codes],
        key=lambda code: int(by_code.loc[code, "rank"]),
        reverse=True,
    ) if allow_new_buys else []
    optional_limit = max(0, max_replacements - len(mandatory_sells)) if allow_new_buys else 0
    optional_sells = optional_candidates[:optional_limit]
    sell_codes = list(dict.fromkeys(mandatory_sells + optional_sells))
    target_codes = [code for code in valid_previous if code not in sell_codes]
    if allow_new_buys:
        for code in ranked_codes:
            if len(target_codes) >= portfolio_size:
                break
            if code not in target_codes:
                target_codes.append(code)

    target = by_code.loc[target_codes].copy().reset_index(drop=True)
    target["action"] = np.where(target["code"].isin(previous_codes), "继续持有", "模拟买入")
    target_total = 1.0 if allow_new_buys else min(1.0, len(target) * max_position_weight)
    target["target_weight"] = capped_inverse_volatility_weights(
        target["volatility_20_pct"], max_position_weight, target_total
    )
    target["target_weight"] = target["target_weight"].round(6)
    target_columns = [
        "rank", "code", "name", "close", "score", "volatility_20_pct", "target_weight", "action"
    ]
    target = target[target_columns]

    trade_rows = []
    for code in sell_codes:
        old = previous_by_code.get(code, {})
        trade_rows.append(
            {
                "action": "模拟卖出",
                "code": code,
                "name": old.get("name", ""),
                "reference_price": old.get("close"),
                "reason": "不再满足条件" if code in mandatory_sells else "排名跌出目标区间",
            }
        )
    for row in target[target["action"] == "模拟买入"].itertuples(index=False):
        trade_rows.append(
            {
                "action": "模拟买入",
                "code": row.code,
                "name": row.name,
                "reference_price": row.close,
                "reason": "补足目标组合",
            }
        )
    trades = pd.DataFrame(trade_rows, columns=["action", "code", "name", "reference_price", "reason"])
    buy_count = int((trades["action"] == "模拟买入").sum()) if not trades.empty else 0
    sell_count = int((trades["action"] == "模拟卖出").sum()) if not trades.empty else 0
    summary = {
        "previous_count": len(previous_codes),
        "target_count": len(target),
        "buy_count": buy_count,
        "sell_count": sell_count,
        "one_way_turnover": float(max(buy_count, sell_count) / max(portfolio_size, 1)),
        "portfolio_size": portfolio_size,
        "max_replacements": max_replacements,
        "max_position_weight": max_position_weight,
        "mode": mode,
        "allow_new_buys": bool(allow_new_buys),
        "invested_weight": float(target["target_weight"].sum()),
        "cash_weight": float(1.0 - target["target_weight"].sum()),
    }
    state = {
        "version": SYSTEM_VERSION,
        "market_date": market_date,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "target": dataframe_records(target),
        "trades": dataframe_records(trades),
        "summary": summary,
    }
    if mode == "update":
        PAPER_PORTFOLIO_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"enabled": True, "target": target, "trades": trades, "summary": summary, "reused": False}


def compute_run_fingerprint(args: argparse.Namespace, snapshot_info: dict, stocks: list[Stock]) -> tuple[str, dict]:
    manifest = []
    for stock in stocks:
        path = CACHE_DIR / f"{stock.code}.csv"
        if path.exists():
            stat = path.stat()
            manifest.append([stock.code, stat.st_size, stat.st_mtime_ns])
    payload = {
        "version": SYSTEM_VERSION,
        "code_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "arguments": vars(args),
        "snapshot_hash": snapshot_info.get("hash"),
        "history_manifest": manifest,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20], {
        "history_files": len(manifest),
        "code_hash": payload["code_hash"],
    }


def save_outputs(
    picks: pd.DataFrame,
    metrics: dict,
    model_bundle: dict,
    portfolio: dict,
    news_summary: pd.DataFrame,
    news_details: pd.DataFrame,
    entry_plan: pd.DataFrame,
    universe_date: str,
    universe_label: str,
    prefilter_count: int,
    min_average_amount_million: float,
    failures: list[str],
) -> tuple[Path, Path, Path | None, Path | None, Path | None, Path | None]:
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    market_date = metrics["latest_market_date"].replace("-", "")
    csv_path = OUTPUT_DIR / f"候选股票_{market_date}_{run_stamp}.csv"
    report_path = OUTPUT_DIR / f"选股报告_{market_date}_{run_stamp}.md"
    portfolio_path = OUTPUT_DIR / f"模拟持仓_{market_date}_{run_stamp}.csv"
    trades_path = OUTPUT_DIR / f"模拟调仓_{market_date}_{run_stamp}.csv"
    news_path = OUTPUT_DIR / f"候选新闻_{market_date}_{run_stamp}.csv"
    entry_path = OUTPUT_DIR / f"次日买入观察_{market_date}_{run_stamp}.csv"
    model_path = MODEL_DIR / f"ensemble_{market_date}_{run_stamp}.joblib"
    metrics_path = MODEL_DIR / f"metrics_{market_date}_{run_stamp}.json"
    display = picks.rename(
        columns={
            "rank": "排名",
            "code": "股票代码",
            "name": "股票名称",
            "board": "板块",
            "date": "行情日期",
            "close": "收盘价",
            "score": "模型评分",
            "ret_20_pct": "20日涨跌幅(%)",
            "volatility_20_pct": "年化波动率(%)",
            "atr_14_pct": "14日ATR(%)",
            "amount_20_million": "20日平均成交额(百万元)",
            "turnover_20": "20日平均换手率",
        }
    )
    display.to_csv(csv_path, index=False, encoding="utf-8-sig")
    saved_portfolio_path: Path | None = None
    saved_trades_path: Path | None = None
    saved_news_path: Path | None = None
    saved_entry_path: Path | None = None
    if portfolio.get("enabled"):
        target = portfolio["target"].rename(
            columns={
                "rank": "模型排名", "code": "股票代码", "name": "股票名称", "close": "参考收盘价",
                "score": "模型评分", "volatility_20_pct": "年化波动率(%)",
                "target_weight": "目标权重", "action": "操作",
            }
        )
        target.to_csv(portfolio_path, index=False, encoding="utf-8-sig")
        saved_portfolio_path = portfolio_path
        trades = portfolio["trades"].rename(
            columns={
                "action": "操作", "code": "股票代码", "name": "股票名称",
                "reference_price": "参考价格", "reason": "原因",
            }
        )
        trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
        saved_trades_path = trades_path
    if not news_details.empty:
        news_display = news_details.rename(
            columns={
                "code": "股票代码", "name": "股票名称", "title": "新闻标题", "content": "新闻内容",
                "published_at": "发布时间", "source": "文章来源", "url": "新闻链接",
                "risk_terms": "风险关键词", "positive_terms": "正面关键词",
            }
        )
        news_display.to_csv(news_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")
        saved_news_path = news_path
    if not entry_plan.empty:
        entry_display = entry_plan.rename(
            columns={
                "rank": "模型排名", "code": "股票代码", "name": "股票名称", "close": "参考收盘价",
                "score": "模型评分", "portfolio_action": "模拟组合操作", "target_weight": "模拟目标权重",
                "entry_lower": "条件区间下限", "entry_upper": "条件区间上限",
                "max_chase_price": "最高追价", "invalidation_price": "观察失效价",
                "entry_decision": "次日条件", "news_risk": "新闻风险",
                "risk_terms": "风险关键词", "latest_title": "最新新闻", "latest_url": "新闻链接",
            }
        )
        entry_display.to_csv(entry_path, index=False, encoding="utf-8-sig")
        saved_entry_path = entry_path
    joblib.dump(model_bundle, model_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [
        f"# {universe_label} AI 候选股票报告",
        "",
        f"- 系统版本：V{metrics['system_version']}",
        f"- 行情日期：{metrics['latest_market_date']}",
        f"- 股票池快照：{universe_date}",
        f"- 快照来源：{metrics['snapshot']['source']}",
        f"- 快照哈希：{metrics['snapshot']['hash']}",
        f"- 运行指纹：{metrics['run_fingerprint']}",
        f"- 流动性预筛股票数：{prefilter_count}",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 因子数量：{metrics['feature_count']}",
        f"- 融合模型：{'、'.join(metrics['models'])}",
        f"- 可用有标签样本：{metrics['available_label_rows']:,}",
        f"- 最终训练抽样：{metrics['train_rows']:,}",
        f"- 滚动验证：{metrics['cv_folds']}折 × {metrics['cv_days']}个交易日",
        f"- 滚动验证区间：{metrics['valid_start']}～{metrics['valid_end']}",
        f"- 验证样本：{metrics['valid_rows']:,}",
        f"- 无未来信息动态融合 Rank IC：{metrics['validation_rank_ic']:.4f}",
        f"- 无未来信息动态融合 Rank ICIR：{metrics['validation_rank_icir']:.4f}",
        f"- 可交易性过滤后股票数：{metrics['eligible_stocks']}",
        f"- 允许板块：{'、'.join(metrics['allowed_boards'])}",
        f"- 收盘价范围：{metrics['min_price']:.2f}～{metrics['max_price']:.2f}元",
        f"- 行情下载失败数：{len(failures)}",
        f"- 新闻模式：{metrics['news']['mode']}，回看{metrics['news']['lookback_days']}个自然日",
        f"- 新闻接口成功/缓存：{metrics['news']['available_stocks']}只，未知：{metrics['news']['unknown_stocks']}只",
        f"- 模型健康闸门：{metrics['entry_gate']['status']}",
        "",
        "## 候选名单",
        "",
        "|排名|代码|名称|板块|收盘价|模型评分|20日涨跌幅%|年化波动率%|20日平均成交额(百万元)|",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in picks.itertuples(index=False):
        rows.append(
            f"|{row.rank}|{row.code}|{row.name}|{row.board}|{row.close:.2f}|{row.score:.2f}|"
            f"{row.ret_20_pct:.2f}|{row.volatility_20_pct:.2f}|{row.amount_20_million:.2f}|"
        )
    rows += [
        "",
        "## 模型滚动验证",
        "",
        "|模型|平均 Rank IC|融合权重|最终训练轮数|",
        "|---|---:|---:|---:|",
    ]
    for name in metrics["models"]:
        rows.append(
            f"|{name}|{metrics['model_rank_ic'][name]:.4f}|"
            f"{metrics['ensemble_weights'][name]:.2%}|{metrics['best_iterations'][name]}|"
        )
    rows.append(f"|动态融合|{metrics['validation_rank_ic']:.4f}|100.00%|-|")
    rows += [
        "",
        "验证期融合权重严格只使用更早验证折的结果；第1折无历史验证信息，因此使用等权。当前最终权重使用所有已结束验证折计算，并进行20%等权收缩。",
    ]
    backtest = metrics.get("backtest", {})
    if backtest:
        rows += [
            "",
            "## 滚动样本外 TopK 模拟",
            "",
            f"- 非重叠5日持有期数：{backtest['periods']}",
            f"- 平均5日毛收益：{backtest['gross_5d_return']:.2%}",
            f"- 扣成本平均5日收益：{backtest['net_5d_return']:.2%}",
            f"- 股票池等权基准平均5日收益：{backtest['benchmark_5d_return']:.2%}",
            f"- 扣成本平均5日超额收益：{backtest['excess_5d_return']:.2%}",
            f"- 模拟年化收益：{backtest['annualized_return']:.2%}",
            f"- 模拟夏普比率：{backtest['sharpe']:.2f}",
            f"- 相对股票池等权基准信息比率：{backtest['information_ratio']:.2f}",
            f"- 模拟最大回撤：{backtest['max_drawdown']:.2%}",
            f"- 正收益期占比：{backtest['hit_rate']:.2%}",
            f"- 平均换手比例：{backtest['average_turnover']:.2%}",
            f"- 完整换手成本假设：{backtest['transaction_cost']:.2%}",
        ]
    if portfolio.get("enabled"):
        summary = portfolio["summary"]
        rows += [
            "",
            "## 模拟组合与调仓",
            "",
            f"- 目标持股：{summary['target_count']}只",
            f"- 模拟买入：{summary['buy_count']}只",
            f"- 模拟卖出：{summary['sell_count']}只",
            f"- 单向换手比例：{summary['one_way_turnover']:.2%}",
            f"- 单股最大目标权重：{summary['max_position_weight']:.2%}",
            f"- 目标股票仓位/现金：{summary.get('invested_weight', 1.0):.2%} / {summary.get('cash_weight', 0.0):.2%}",
            f"- 每日最多主动替换：{summary['max_replacements']}只（失去可交易资格的股票强制移出）",
            "",
            "|操作|排名|代码|名称|参考价|模型评分|目标权重|",
            "|---|---:|---:|---|---:|---:|---:|",
        ]
        for row in portfolio["target"].itertuples(index=False):
            rows.append(
                f"|{row.action}|{row.rank}|{row.code}|{row.name}|{row.close:.2f}|"
                f"{row.score:.2f}|{row.target_weight:.2%}|"
            )
        for row in portfolio["trades"].itertuples(index=False):
            if row.action == "模拟卖出":
                price = "" if pd.isna(row.reference_price) else f"{float(row.reference_price):.2f}"
                rows.append(f"|模拟卖出|-|{row.code}|{row.name}|{price}|-|-|")
    if not entry_plan.empty:
        rows += [
            "",
            "## 下一交易日条件观察",
            "",
            "这些价格由前收盘价和14日ATR机械计算，只是限价观察区间，不是对次日最低价的预测。盘前出现重大公告、停牌、涨跌停或新闻无法核实时应跳过。",
            "",
            f"- 模型健康闸门：**{metrics['entry_gate']['status']}**",
            f"- 闸门原因：{'；'.join(metrics['entry_gate']['reasons']) if metrics['entry_gate']['reasons'] else '全部检查通过'}",
            "",
            "|排名|代码|名称|组合操作|条件区间|最高追价|观察失效价|新闻风险|次日条件|",
            "|---:|---:|---|---|---:|---:|---:|---|---|",
        ]
        for row in entry_plan.itertuples(index=False):
            rows.append(
                f"|{row.rank}|{row.code}|{row.name}|{row.portfolio_action}|"
                f"{row.entry_lower:.2f}～{row.entry_upper:.2f}|{row.max_chase_price:.2f}|"
                f"{row.invalidation_price:.2f}|{row.news_risk}|{row.entry_decision}|"
            )
    if not news_summary.empty:
        rows += [
            "",
            "## 候选股新闻复核",
            "",
            "新闻风险由关键词规则标注，可能存在否定句、旧闻转载或标题歧义，必须打开原文核实。正面关键词不直接提高模型分数。",
            "",
            "|代码|名称|近期新闻数|风险标注|风险关键词|最新新闻|",
            "|---:|---|---:|---|---|---|",
        ]
        pick_codes = set(picks["code"].astype(str))
        for row in news_summary[news_summary["code"].astype(str).isin(pick_codes)].sort_values("code").itertuples(index=False):
            title = str(row.latest_title).replace("|", " ").replace("[", "").replace("]", "")
            link = f"[{title}]({row.latest_url})" if row.latest_url and title else "-"
            rows.append(
                f"|{row.code}|{row.name}|{row.news_count}|{row.news_risk}|{row.risk_terms or '-'}|{link}|"
            )
        if not news_details.empty:
            rows += ["", "### 最新新闻链接", ""]
            details = news_details[news_details["code"].astype(str).isin(pick_codes)].sort_values(
                "published_at", ascending=False
            )
            for code, part in details.groupby("code", sort=False):
                stock_name = str(part.iloc[0]["name"])
                rows.append(f"- **{code} {stock_name}**")
                for item in part.head(3).itertuples(index=False):
                    title = str(item.title).replace("[", "").replace("]", "")
                    published = pd.Timestamp(item.published_at).strftime("%m-%d %H:%M")
                    rows.append(f"  - {published} [{title}]({item.url})（{item.source}）")
    rows += [
        "",
        "## 使用说明",
        "",
        "模型评分表示股票在当前股票池中的相对排序，不是上涨概率。名单应在收盘数据完整后生成，供下一交易日前人工复核。",
        "",
        f"过滤规则包括：ST/退市标记、行情过期、无成交、上市历史不足{MIN_HISTORY_ROWS}日、20日平均成交额低于{min_average_amount_million:.0f}百万元、板块不在{'/'.join(metrics['allowed_boards'])}、收盘价不在{metrics['min_price']:.2f}～{metrics['max_price']:.2f}元。程序未自动判断次日临时停牌、公告风险或下单时涨跌停状态。",
        "",
        "每日股票池快照已经锁定，但历史滚动模拟仍只覆盖当前缓存中的股票，尚未包含已经退市且不在当前数据源中的股票，因此仍有幸存者偏差。年化收益等指标用于模型版本比较，不代表可实现的实盘收益。",
        "",
        "模拟持仓是假设成交的研究账户，不会读取券商真实持仓，也不会自动下单。",
        "",
        "次日条件观察不构成买入推荐。程序没有盘中盘口、委托队列或次日突发信息，实际价格超过最高追价、新闻风险未核实或无法成交时应放弃，而不是追价。",
        "",
        "> 本报告仅用于量化研究和软件测试，不构成投资建议，也不保证未来收益。",
    ]
    if failures:
        rows += ["", "## 下载失败明细", "", *[f"- {item}" for item in failures[:30]]]
    report_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return (
        csv_path, report_path, saved_portfolio_path, saved_trades_path,
        saved_news_path, saved_entry_path,
    )


def main() -> int:
    args = parse_args()
    if args.min_price < 0 or args.max_price <= args.min_price:
        raise ValueError("股价范围无效：必须满足 0 <= min_price < max_price")
    if args.transaction_cost < 0:
        raise ValueError("交易成本不能为负数")
    if args.max_train_rows != 0 and args.max_train_rows < 10000:
        raise ValueError("max_train_rows 必须为0或至少10000")
    if args.news_lookback_days < 1 or args.news_lookback_days > 90:
        raise ValueError("news_lookback_days 必须在1到90之间")
    if args.news_workers < 1 or args.news_workers > 20:
        raise ValueError("news_workers 必须在1到20之间")
    if args.portfolio_mode != "off":
        if args.portfolio_size < 5:
            raise ValueError("portfolio_size 至少为5")
        if args.max_replacements < 0:
            raise ValueError("max_replacements 不能为负数")
        if not 0 < args.max_position_weight <= 1:
            raise ValueError("max_position_weight 必须在0到1之间")
        if args.max_position_weight * args.portfolio_size < 1:
            raise ValueError("单股权重上限乘以目标持股数必须不小于100%")
    model_names = [item.strip().lower() for item in args.models.split(",") if item.strip()]
    invalid_models = sorted(set(model_names) - set(SUPPORTED_MODELS))
    if not model_names or invalid_models:
        raise ValueError(f"模型名称无效：{invalid_models or args.models}")
    allowed_boards = [item.strip() for item in args.allowed_boards.split(",") if item.strip()]
    valid_boards = {"主板", "创业板", "科创板", "北交所"}
    invalid_boards = sorted(set(allowed_boards) - valid_boards)
    if not allowed_boards or invalid_boards:
        raise ValueError(f"允许板块无效：{invalid_boards or args.allowed_boards}")
    ensure_dirs()
    print("1/4 获取股票池并进行流动性预筛...")
    snapshot_info = {"mode": "component", "reused": False, "source": "csi300-component-cache", "hash": "n/a"}
    if args.universe == "all-a":
        stocks, universe_date, universe_label, snapshot_info = fetch_all_a_universe(
            args.prefilter_amount_million,
            args.prefilter_limit,
            args.snapshot_mode,
            args.allow_intraday,
        )
    else:
        stocks, universe_date, universe_label = fetch_csi300_universe()
    if args.max_stocks > 0:
        stocks = stocks[: args.max_stocks]
        print(f"[测试模式] 仅处理前 {len(stocks)} 只股票")
    prefilter_count = len(stocks)
    print(f"股票池：{universe_label}，快照：{universe_date}，预筛股票数：{prefilter_count}")

    if snapshot_info.get("reused") and not args.force_full:
        print("2/4 今日快照已锁定，复用对应本地历史缓存...")
        available = [stock for stock in stocks if (CACHE_DIR / f"{stock.code}.csv").exists()]
        available_codes = {stock.code for stock in available}
        failures = [f"{stock.code} {stock.name}: 缺少本地缓存" for stock in stocks if stock.code not in available_codes]
    else:
        print("2/4 更新前复权日线行情...")
        available, failures = update_histories(stocks, args.years, args.workers, args.force_full)
    minimum = min(80, max(10, len(stocks) // 2))
    if len(available) < minimum:
        raise RuntimeError(f"成功股票数过少：{len(available)}/{len(stocks)}")

    print(f"3/4 计算{len(MODEL_FEATURES)}个因子并训练多模型融合（{', '.join(model_names)}）...")
    panel = build_panel(available)
    picks, ranked, metrics, model_bundle = train_and_select(
        panel,
        args.top_k,
        args.min_average_amount_million,
        allowed_boards,
        args.min_price,
        args.max_price,
        model_names,
        args.cv_folds,
        args.cv_days,
        args.transaction_cost,
        args.max_train_rows,
    )

    run_fingerprint, manifest_info = compute_run_fingerprint(args, snapshot_info, available)
    entry_gate = evaluate_entry_gate(metrics)
    portfolio = build_paper_portfolio(
        ranked,
        metrics["latest_market_date"],
        args.portfolio_size,
        args.max_replacements,
        args.max_position_weight,
        args.portfolio_mode,
        entry_gate["passed"],
    )
    news_candidates = picks[["code", "name"]].copy()
    if portfolio.get("enabled") and not portfolio["target"].empty:
        news_candidates = pd.concat(
            [news_candidates, portfolio["target"][["code", "name"]]],
            ignore_index=True,
        ).drop_duplicates("code")
    print(f"  抓取并缓存{len(news_candidates)}只候选/持仓股票的相关新闻...")
    news_summary, news_details = fetch_news_bundle(
        news_candidates,
        args.news_lookback_days,
        args.news_workers,
        args.news_mode,
    )
    entry_plan = build_next_day_entry_plan(picks, portfolio, news_summary, entry_gate)
    metrics["system_version"] = SYSTEM_VERSION
    metrics["snapshot"] = snapshot_info
    metrics["run_fingerprint"] = run_fingerprint
    metrics["history_manifest"] = manifest_info
    metrics["portfolio_summary"] = portfolio.get("summary", {})
    metrics["entry_gate"] = entry_gate
    unknown_stocks = int(news_summary["news_risk"].isin(["未知", "未检查"]).sum()) if not news_summary.empty else len(news_candidates)
    metrics["news"] = {
        "mode": args.news_mode,
        "lookback_days": int(args.news_lookback_days),
        "candidate_stocks": int(len(news_candidates)),
        "available_stocks": int(len(news_candidates) - unknown_stocks),
        "unknown_stocks": unknown_stocks,
        "articles": int(len(news_details)),
        "high_risk_stocks": int((news_summary["news_risk"] == "高风险复核").sum()) if not news_summary.empty else 0,
        "caution_stocks": int((news_summary["news_risk"] == "谨慎复核").sum()) if not news_summary.empty else 0,
        "method": "keyword-risk-overlay-not-used-as-model-training-label",
    }
    metrics["historical_universe_warning"] = (
        "Daily universe is locked, but historical validation still uses stocks present in the current cached universe."
    )

    print("4/4 保存候选名单和中文报告...")
    csv_path, report_path, portfolio_path, trades_path, news_path, entry_path = save_outputs(
        picks,
        metrics,
        model_bundle,
        portfolio,
        news_summary,
        news_details,
        entry_plan,
        universe_date,
        universe_label,
        prefilter_count,
        args.min_average_amount_million,
        failures,
    )
    print(picks.to_string(index=False))
    print(f"\n滚动验证融合 Rank IC：{metrics['validation_rank_ic']:.4f}")
    print(f"滚动验证融合 Rank ICIR：{metrics['validation_rank_icir']:.4f}")
    print(f"候选名单：{csv_path}")
    if portfolio_path:
        print(f"模拟持仓：{portfolio_path}")
    if trades_path:
        print(f"模拟调仓：{trades_path}")
    if news_path:
        print(f"候选新闻：{news_path}")
    if entry_path:
        print(f"次日买入观察：{entry_path}")
    print(f"中文报告：{report_path}")
    print("提醒：模型评分不是上涨概率，结果仅用于研究，不构成投资建议。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
