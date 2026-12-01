# PR3896测试入口

统一操作说明见[仓库README](../../../README.md)。本目录支持smoke、all、tails-smoke、tails-all；推荐使用仓库根目录run.sh一次运行整块及非整块测试。所有结果均写入本仓库results，不能混入旧Q4历史结果。

当前PR head派生优化入口另为：bash run_optimized.sh pr3896（从仓库根目录执行）。使用upstream_49a5122/core.py作为直接原版、optimized_core.py作为优化版；详见根README末尾说明。原upstream/历史固定提交及run.sh不变，不要混用两个版本的报告。