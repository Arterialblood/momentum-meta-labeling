# AML cohort 口径更正与累计曲线（2026-12-13）

图：aml-cohort-curve-rf-v1.png（RF v1 OOF，按入场日期 cohort 平均，
未选中信号记 0，毛收益，持有期重叠，仅描述性）。

## 口径更正（重要，报告勿用旧数直接对比）
aml-cost-era-sensitivity-2026-12-13.md 中「cohort 等权 filter
+3.80 bps/cohort」是只对被选中（p>0.5）信号先平均、且只含
3,296 个有选中信号的 cohort，与 baseline +2.87 bps/cohort
（全部 3,713 个 cohort）分母不同，不可直接对比。

同口径复算（未选中记 0、全部 3,713 个 cohort）：
- baseline cohort 均值 +2.87 bps，累计 +106.4%
- filter cohort 均值 +2.78 bps，累计 +103.4%
即 cohort 等权下 filter 略低于 baseline，与事件等权
（-0.68 → +4.62 bps）结论方向不同。原因：2015 年前每天约
10 个资产（期货+外汇，filter 在该时代有害，见时代拆分
2010–2014 差 -6.64 bps），cohort 等权放大了早期；
事件等权由 2015 后股票时代主导。

报告建议：主口径事件等权（已定），cohort 作附录时必须用
同口径 +2.78 vs +2.87 并解释时代构成差异；不要引用 +3.80
与 +2.87 对比。累计曲线因持有期重叠（每 5 日一事件、持有
至多 10 日）不能当作可交易组合净值，图注须声明。
