# AML Project 设计稿：Meta-labeling 能否提升简单交易规则的实际表现？

截止：2026-12-17 23:00（Europe/Paris）｜个人报告约 5 页｜必须用到至少一种 AML 课程技术
状态：研究问题已于 2026-12-13 凌晨与 Bohong 确认；标的与数据待确认（默认 SPY 小时线）。

## 研究问题

Meta-labeling（López de Prado, *Advances in Financial Machine Learning*, Ch3）能否真正提升一个简单交易规则的实际表现？

书的核心主张：直接预测涨跌方向信噪比极低，ML 学不到东西；把问题拆成方向（side，由简单规则决定）与仓位（size，由 ML 决定下不下注、下多大），ML 才有用武之地。本项目验证该主张在真实数据上是否成立——结果无论正负都有结论：提升则支持「ML 只做过滤与仓位管理」；不提升则说明该主张有适用边界，二级模型学到的只是噪声。

## 实验设计

- **一级模型（定方向）**：均线交叉或动量规则，只输出做多/做空信号。
- **标签**：triple-barrier method（Ch3）——止盈线、止损线（按波动率缩放）、时间上限谁先触发决定标签；meta-label = 一级信号最终是否盈利（1/0）。
- **二级模型（定仓位）**：随机森林 / XGBoost（AML Session 7），学习「什么市场状态下规则信号可信」，输出成功概率，按概率映射仓位大小。
- **特征**：市场状态变量——波动率、趋势强度、fracdiff 价格（Ch5）、成交量变化等；样本权重按标签 uniqueness（Ch4）。
- **验证**：Purged K-Fold CV + embargo 训练（Ch7）；CPCV 生成多条回测路径（Ch12）；超参用贝叶斯优化（AML Session 8，Optuna）。
- **对照组**：同一规则、不加 meta-labeling、固定仓位。两组只差二级模型一个变量（消融）。
- **评估指标**：precision、夏普比率、最大回撤、Deflated Sharpe Ratio（Ch14）；报告 CPCV 多路径的分布而非单条曲线。

## 课程技术映射（报告主角）

- Session 7 Trees, Forests and Boosting：二级模型本体（随机森林 vs XGBoost 的选择要有理由，不是擂台）。
- Session 8 Model Order Selection：CV 框架与贝叶斯优化调参；讨论普通 KFold 在标签重叠时的泄漏问题，引出 purged CV。
- AFML 提供金融问题设定：标注、采样、防泄漏验证、回测统计。

## 数据（已确认：VOLARE 全部三类，50 个资产面板）

Bohong 于 2026-12-13 凌晨拍板：用 VOLARE 已实现波动率数据库的股票+期货+外汇三类合并面板（优于 CRSP 横截面与 Binance 单资产方案：特征现成、数据干净零摩擦、高低价可判 barrier 触发）。

- 股票：40 只美股大盘蓝筹（AAPL、MSFT、NVDA、TSLA 等），2015-01-02 至 2026-10-30，每只 2975 个交易日，共 119,000 行；含 OHLC、volume、trades、指数归属与全套已实现波动率度量。已传 Drive `01_研究/realized_variance_stocks_20261030.csv`（75.7 MB），本地副本在 `hidden_files/aml-data/`，已验证无缺失。
- 期货：C、CL、ES、GC、NG，2009–2026，每资产约 4400 天；外汇：AUDUSD、EURUSD、GBPUSD、USDCAD、USDJPY，同上。本地 CSV 已备好（同目录）。
- 设计：一级规则为时间序列动量（CTA 式趋势信号，跨资产类别统一），CUSUM 式事件采样，triple-barrier 标注（barrier 宽度用 rv 缩放、高低价判触发），二级随机森林/XGBoost 用已实现波动率状态特征（半方差不对称、跳跃成分 rv−bv、quarticity 等）学习信号可信度并定仓位；purged CV + CPCV 验证；对照组为无 meta-labeling 固定仓位。
- 限制与处理：股票为现存蓝筹、2015 年以来偏牛市，生存者/选择偏差须在报告中讨论；期货连续合约换月处理未知，须检查收益异常值（换月跳变）并处理；日频无 tick，dollar bars 不适用，用事件采样替代并说明。
- 备选数据源（未采用）：Drive 里 CRSP 日频面板、Binance public data。

## 时间线（与现有计划对齐）

- 12-13/14：数据管线 + 一级规则 + triple-barrier 标注跑通（对应里程碑阶段 1–3）。
- 12-15/16：特征、二级模型、purged CV 调参（金融市场集中学习日，AML 只占边角时间，需提前量）。
- 12-17：CPCV 回测、指标汇总、写报告、23:00 前提交。

## 风险与折中

- 信号太少 → 降低规则阈值或换更高频数据；二级模型过拟合 → 限制树深、样本权重、只用少量状态特征。
- 若 meta-labeling 无提升，如实报告并分析原因（状态特征无信息 / 样本量不足），这本身是合格结论。
