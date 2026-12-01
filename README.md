# MHA精度与加速比自测

从Q4迁移的独立MHA验证仓库，仅保留固定上游源码、MHA用例、精度检查、计时和汇总，不包含mHC及历史性能结果。本仓库第一次NPU测量尚待执行，不把旧仓库结果当作本轮结果。

## 测试范围

- BF16输入、内核原生BF16输出，B=H=1、D=128，非因果、无dropout。不是默认FP32输出示例的验收。
- 整块：S=4096、3584；对比旧TL、PR静态TL、PR动态TL和AC。
- 非整块：S=1、63、64、65、127、129、193、255、3583、3585、4095、4097；仅比较PR动态TL和AC，不做Host补齐。
- 一个动态TL内核在每个进程中复用该组全部长度；编译不计时。
- TL旧版80364b3d9758854a9692cc0f14089025f54d3f3f；PR3896固定86dccfce8266818a7f6278de84b5c28b9851fa46；AC固定ba5162411c919e15fbabb28298e8b420c11ad905。
- 原始TL源码按原字节保存并校验SHA256；不重新安装TileLang编译器。

## 精度及计时

CPU端FP32计算参考Attention后转BF16。输出shape、dtype须匹配，无NaN或Inf，同时相对L2误差<=0.01、最大绝对误差<=0.02。检查每条实现与参考以及实现间一致性；所有检查通过才计时。该标准不同于上游test_mha.py的最大范数相对误差rel<0.05。

每规格3个独立进程，每进程预热100次、10轮、每轮100次。保存Event和wall耗时，轮次及进程均取中位数；轮换实现测量顺序。AC/TL>1表示TL更快。

AC支持per_call与cached两种模式：前者每次生成metadata并计时，后者提前生成并复用、排除生成耗时。不能把per_call差距当作纯Attention内核差距。原方法每规格每模式测3个独立进程。

## NPU服务器重跑

沿用现有zwh环境，先加载本机实际安装的CANN set_env.sh。以下仅复用旧Q4已经安装的AC运行依赖，不读取其测试代码或历史结果。

```bash
conda activate zwh
cd /home/z30086261
git clone https://github.com/zhangwenhao91/Q4_test.git
cd Q4_test
bash setup_runtime.sh /home/z30086261/Q4
export ASCEND_RT_VISIBLE_DEVICES=4  # 修改为实际空闲卡
bash run.sh smoke
```

确认smoke精度成功后：

```bash
bash run.sh all
```

smoke覆盖全部14个长度，all重新执行两组完整检查和性能测量。结果位于唯一的results/mha-pr3896时间戳目录，脚本会输出目录。将两份summary.txt内容贴入本仓库error.txt并推送；出错贴runner.log完整异常。尽量同时提交metadata.json、correctness.json、timings.csv、summary.json、revision.txt、pip-freeze.txt、npu-smi.txt到captures目录，便于核实设备和原始数据。

setup_runtime.sh通过符号链接复用旧Q4的third_party/ops-transformer-q4fa和q4fa-opp，保留源码提交及已编译库SHA256校验。运行期间请保留这两个目录；不会复制整个旧仓库，也不会重装软件。若原生依赖已丢失，先恢复对应固定版本的q4fa安装，不用其他AC实现代替。

## 文件位置

| 文件 | 用途 |
|---|---|
| run.sh | 一键执行整块与非整块smoke/all |
| setup_runtime.sh | 关联已有AC源码及安装依赖 |
| operators/spec_v1/bench.py | 独立MHA精度与Event/wall计时框架 |
| operators/spec_v1/mha_bf16.py | 旧TL和AC调用封装 |
| operators/spec_v1/upstream_mha | 固定旧TL源码及许可证 |
| operators/mha/pr3896/bench_pr.py | PR静态、动态及非整块测试 |
| operators/mha/pr3896/upstream | 固定PR源码及许可证 |
| operators/mha/pr3896/summarize.py | 无NPU汇总计时与逐进程加速比 |

测试环境由新运行实际记录，不能假定为32核950DT。当前用例仅覆盖Q和KV等长，不覆盖独立sq/T、完整MHA投影层或反向。


## 按对方测试方法重跑

新增`operators/mha/peer_method`，来源leonardzzZ/tilelang-op-tests固定17dfb9c11e690c87f66c119e38844e3045a84f40。upstream保留原文件，tests保留执行版本，source.json保存两组SHA256。

沿用现有环境和setup_runtime.sh关联的AC安装，执行：

```bash
git pull --ff-only
bash operators/mha/peer_method/run.sh smoke
# smoke成功后：
bash operators/mha/peer_method/run.sh all
```

此入口与原`bash run.sh all`分开。对方正确性表为11组配置、16组shape，含sq≠T、动态Q和KV、KV对齐到128、最大64K；其TL自身性能测试含4个shape并对比PyTorch SDPA；AC对比包含8个shape，非对齐Q使用动态TL，对齐点使用静态TL。

保留对方的FP32 TL输出、BF16 AC输出；参考为NPU SDPA结果转FP32，逐元素allclose(rtol=atol=0.05)。保留其msprof_detail及30/500参数用于TL/SDPA性能测试，msprof及2/5用于AC对比，AC对比默认1轮。该结果不能作为同输出类型、CPU FP32参考或原Event方法的等价重测；AC性能脚本本身不核对AC结果精度，不声称补做了此项。

执行版本可选择cached或per_call；cached与对方提前生成metadata的边界一致，per_call将生成操作移入每次计时调用。upstream保留对方原文件用于溯源。

外层运行脚本增加环境留档和JUnit检查，任何skip都不算完整通过。环境仍使用我们固定版本的AC依赖，不假定与对方服务器相同。完整运行含64K大规格，执行时间和内存占用会明显高于之前小规格。

结果写入results/mha-peer独立目录。请把runner.log中[correctness]、[perf]行、pytest结尾及summary.txt贴到error.txt；失败提供完整异常。本地仅完成静态检查，NPU正确性及加速比待实测。


## 四组统一重跑 最新入口

本次按“原方法/对方方法 × per_call/cached”运行四组，覆盖各自完整规格。旧的仅per_call说明由本节及执行代码替代。

```bash
git pull --ff-only
bash run_matrix.sh smoke
# smoke所有组成功后：
bash run_matrix.sh all
```

结果位于一个独立results/mha-matrix时间戳目录。原方法每模式包含aligned、tails两个子目录，对方方法每模式一个子目录，共6个子目录，汇总到根目录summary.txt；请把该summary.txt贴到error.txt。任何子任务失败会停止并保留日志，不生成完整矩阵成功结论。

| 方法 | cached | per_call |
|---|---|---|
| 原方法 | 原版/PR、整块/非整块；BF16输出；Event计时；metadata生成不计时 | 相同规格和判据；metadata每次生成并计时 |
| 对方方法 | 对方原始metadata复用方式；TL FP32/AC BF16；msprof | 相同规格和判据；metadata每次生成并计时 |

对方方法仍保留其默认AC对比1轮、2/5计时参数，不擅自改为原方法的3进程、10轮。两种方法间还有源码、规格及输出类型差异，不能把加速比变化仅归因于计时器或metadata。

需要单独重跑某组时：

```bash
bash operators/mha/pr3896/run.sh all cached
bash operators/mha/pr3896/run.sh tails-all cached
bash operators/mha/pr3896/run.sh all per_call
bash operators/mha/pr3896/run.sh tails-all per_call
bash operators/mha/peer_method/run.sh all cached
bash operators/mha/peer_method/run.sh all per_call
```


## CANN更新后的AC封装隔离

2026-12-01 smoke日志显示当前cann_ops_transformer Python/C++封装来自CANN 20261125安装，而原生q4fa库仍固定ba516241，首次调用出现“returnSoftmaxLse enabled but nullptr”。仅凭该日志不能确定完整根因，但必须先消除封装与原生库版本混用。

env_recovered.sh现自动准备并优先加载同提交ba516241的本地FA封装，独立JIT目录为third_party/torch-extensions-ba516241-gcc13。系统CANN和Python包不修改，不重编译q4fa内核，不开启LSE或改变计时边界。首次运行会编译匹配版本的FA C++调用扩展，这属于准备开销，不纳入计时。

原始封装、公共头文件和许可证在operators/mha/ac_bridge/upstream，source.json保存固定提交和SHA256。为隔离系统入口点，准备器将包初始化改为仅显式导入FA/metadata，跳过graph converter及其他算子自动发现；数值计算Python/C++封装保持原字节。新运行metadata或device日志记录实际Python封装路径。

更新后重新运行bash run_matrix.sh smoke。若仍失败，提供完整runner.log，不能将版本对齐视为已经通过NPU验证。
