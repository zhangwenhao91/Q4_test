# MHA自测与性能优化

当前唯一生效的基线为对方测试方法及cached metadata模式。根目录run.sh和兼容入口run_matrix.sh均仅运行此模式，不再启动原方法或per_call。后续TL优化以该基线同机重测结果为准，尚未验证的新候选不能宣称超过AC。

## NPU执行

沿用已有zwh、CANN环境和setup_runtime.sh关联的q4fa依赖。首次配置：

```bash
conda activate zwh
cd /home/z30086261/Q4_test
bash setup_runtime.sh /home/z30086261/Q4
export ASCEND_RT_VISIBLE_DEVICES=4  # 按实际空闲卡修改
```

更新和测试：

```bash
git pull --ff-only
bash run.sh smoke
# 全部成功后：
bash run.sh all
```

结果在results/mha-peer时间戳目录，提供summary.txt及失败时的完整runner.log。skip不计为通过。已有四组历史结果保留，不作为新的优化结果。

## 当前测试口径

来源leonardzzZ/tilelang-op-tests提交17dfb9c11e690c87f66c119e38844e3045a84f40，执行的两份测试文件与upstream原文件逐字节一致，并校验SHA256。

- Q/K/V为BF16；TL输出FP32，AC输出BF16，沿用对方类型差异。
- 11组正确性配置共16组shape，包含独立Q/KV长度、动态Q及KV、KV为128倍数、最大64K。
- 精度参考为NPU PyTorch SDPA结果转FP32，逐元素allclose(rtol=atol=0.05)。该标准不是上游rel<0.05，也不是旧方法的相对L2判据。
- TL/SDPA性能使用msprof_detail，预热30、重复500；AC对比使用msprof，预热2、重复5，默认1轮。
- AC metadata在计时前生成一次，调用中复用。性能结果不包含其生成过程；不再提供per_call执行选项。
- AC性能脚本不核对AC数值结果，不能将性能用例通过解释为AC精度通过。
- AC对比8组shape；对齐点用静态TL，非对齐Q用动态TL。全部用例成功不代表TL全部快于AC，默认如实输出加速比。

AC原生库固定ba516241；对应Python/C++封装由operators/mha/ac_bridge离线准备并通过PYTHONPATH优先加载，避免与新CANN系统包混用。只改变本测试进程的导入路径，不替换系统安装；首次JIT编译不计入测量。测试必须保存实际设备信息，不假定为32核950DT。

旧原方法、四组汇总工具及固定源码暂留作历史复现，不在当前入口执行。旧Q4中的已安装AC依赖仍被符号链接引用，运行时需保留对应目录。
