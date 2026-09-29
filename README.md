# Qlib AI 选股研究环境

安装日期：2026-08-04

## 已安装内容

- 项目内 Python 3.11 虚拟环境：`.venv`
- Qlib 0.9.7
- LightGBM 4.7.0
- CatBoost 1.2.10
- XGBoost 3.2.0
- Microsoft Qlib 源码：`qlib-src`
- A 股精简练习数据：`data/cn_data`
- LightGBM + Alpha158 配置：`config/workflow_lightgbm_alpha158.yaml`

这套环境不会替换电脑原有的 Python 3.13。

## 如何使用

在本目录打开 PowerShell，检查安装：

```powershell
powershell -ExecutionPolicy Bypass -File ".\检查Qlib安装.ps1"
```

重新运行完整训练与回测：

```powershell
powershell -ExecutionPolicy Bypass -File ".\运行Qlib回测.ps1"
```

首次运行约需数分钟。Qlib/MLflow 的实验记录保存在 `mlruns` 目录。

## 已验证结果

2026-08-04 已成功完成 LightGBM 训练、预测和 871 个交易日的回测：

- IC：0.04745
- Rank IC：0.04963
- 扣除成本后的年化超额收益：8.6864%
- 扣除成本后的信息比率：1.0204
- 扣除成本后的最大超额回撤：-9.8775%

这些指标仅用于证明程序可以正常运行。数据来自公开 Yahoo Finance 精简样本，存在缺失值、异常跳变和个别复权因子缺失，不可据此直接实盘交易。

## 下一阶段

要生成当前交易日的候选股票，需要接入可持续更新且经过校验的数据源（例如 AkShare 或 Tushare），重新划分训练/验证/测试时间，并加入 ST、停牌、涨跌停和流动性过滤。

## 每日 AI 候选股票 V4（新闻风控与次日条件观察）

每日选股功能已经完成。运行：

```powershell
powershell -ExecutionPolicy Bypass -File ".\运行每日AI选股.ps1"
```

程序会执行以下步骤：

1. 从沪深京全部A股获取当日市场快照，并按自然日锁定数据版本；
2. 排除ST、退市、新上市标记、无成交股票，并按当日成交额预筛前1200只；
3. 从腾讯行情获取前复权日线，失败时尝试新浪行情；
4. 更新每只股票的本地缓存；
5. 过滤上市历史不足260日或20日平均成交额低于1亿元的股票；
6. 默认只保留主板且最新收盘价在5～100元的股票；
7. 计算62个 Alpha158 思路的多周期价量因子；
8. 对 LightGBM、CatBoost、XGBoost 进行3折滚动验证；
9. 每个验证折只根据更早验证折的 Rank IC 动态分配模型权重，防止未来信息泄漏；
10. 进行包含0.2%完整换手成本假设的非重叠5日 TopK 模拟，并与股票池等权基准比较；
11. 生成20只模拟持仓，默认每天最多主动替换3只，并按波动率分配仓位、单股不超过8%；
12. 抓取候选和持仓股票最近14天的东方财富新闻，保存标题、正文、来源和原文链接；
13. 用风险关键词标注需要人工复核的新闻；正面关键词不直接增加模型分数；
14. 根据前收盘价和14日ATR生成下一交易日条件区间、最高追价和观察失效价；
15. 通过模型健康闸门控制新增模拟买入：Rank IC、样本期数、扣成本超额收益和信息比率必须达标；
16. 在 `daily_reports` 输出候选、模拟持仓、模拟调仓、候选新闻、次日买入观察和中文报告。

建议在交易日 16:30 后、行情源完成更新后运行。V3默认禁止在交易日16:30前锁定盘中快照；仅测试时才能显式加入 `--allow-intraday`。模型评分是相对排序，不是上涨概率；程序不会自动下单。

同一自然日再次运行时，默认复用已经锁定的股票池和本地历史缓存，以提高可复现性。如确认需要重新获取当天数据，可使用：

```powershell
.\.venv\Scripts\python.exe daily_selector.py --snapshot-mode refresh
```

默认使用全A股流动性池。仍可运行沪深300模式：

```powershell
.\.venv\Scripts\python.exe daily_selector.py --universe csi300
```

全A股默认参数可以调整，例如扩大到成交额前2000只：

```powershell
.\.venv\Scripts\python.exe daily_selector.py --universe all-a --prefilter-limit 2000
```

首次全A股初始化约需15至30分钟；之后会使用本地缓存。免费数据接口可能临时限流，程序会重试、使用备用源并保留已完成缓存。

主板和股价规则可临时调整。例如同时允许主板和创业板、价格范围3～150元：

```powershell
.\.venv\Scripts\python.exe daily_selector.py --allowed-boards "主板,创业板" --min-price 3 --max-price 150
```

只运行部分模型或调整滚动验证，可以使用：

```powershell
.\.venv\Scripts\python.exe daily_selector.py --models "lightgbm,catboost" --cv-folds 3 --cv-days 40
```

默认每次训练最多抽取40万行，以控制每日运行时间；验证和当日排名仍覆盖完整流动性股票池。设为0可取消限制：

```powershell
.\.venv\Scripts\python.exe daily_selector.py --max-train-rows 0
```

模拟组合默认为20只、每天最多主动替换3只、单股最高8%。这些参数可调整：

```powershell
.\.venv\Scripts\python.exe daily_selector.py --portfolio-size 25 --max-replacements 4 --max-position-weight 0.06
```

模拟组合状态保存在 `state/paper_portfolio.json`。它是假设成交的研究账户，不会读取券商账户，也不会自动下单。只想预览而不更新状态时使用 `--portfolio-mode preview`。

## 盘前新闻刷新

收盘后先运行 `运行每日AI选股.ps1` 完成训练。下一交易日开盘前可以运行：

```powershell
powershell -ExecutionPolicy Bypass -File ".\刷新盘前新闻和买入观察.ps1"
```

盘前脚本只刷新隔夜新闻和条件观察文件，不重新训练模型、不更新股票池、不修改模拟持仓。输出 `盘前新闻_*.csv`、`盘前买入观察_*.csv` 和 `盘前观察报告_*.md`。

新闻来自公开聚合接口，关键词标注可能误判否定句、转载旧闻或与个股关系较弱的行业新闻，必须打开原文人工核实。条件区间是基于前收盘价和ATR的机械区间，不是对次日最低价的预测。

模型健康闸门默认要求：滚动 Rank IC 不低于0.02、至少12个非重叠样本外持有期、扣成本平均5日超额收益为正、信息比率为正。任一条件不满足时，系统会显示“暂停新增模拟买入”。

每日股票池已经按日锁定，但滚动模拟仍使用当前缓存中存在的股票回看历史，尚未覆盖已经退市且不在当前数据源中的证券，因此仍存在幸存者偏差。报告中的年化收益、夏普和回撤仅适合比较模型版本，不能视为可实现的实盘收益。
