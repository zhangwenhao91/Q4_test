# MHA自测与性能优化

当前正式入口仅比较PR #3896固定提交49a5122的原始core.py、当前optimized_core.py及AscendC，沿用对方计时方法和cached metadata。运行bash run_optimized.sh pr3896（全部8规格），或bash run_optimized.sh smoke（仅4096）；run.sh及run_matrix.sh默认转到正式全规格入口。结果写入results/mha-pr3896。旧实验入口已归档至operators/mha/history并禁用；下文历史阶段的实验命令不再作为当前操作指引。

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


## 第一轮性能候选 KV拆分

新增run_optimized.sh，保持peer cached方法、FP32 TL输出及BF16 AC输出。基线文件及默认run.sh不改动。候选由已固定peer源码生成：把KV分成2或4个等长分片，用同一部分Attention内核并行计算FP32输出与LSE，再由第二个TL向量内核按exp(LSE-max)加权合并，得到FP32结果。无PyTorch数值回退，两个内核的执行及输出分配均位于被测函数内。

```bash
git pull --ff-only
bash run_optimized.sh smoke
# smoke精度通过、计时口径复核后再扩展：
bash run_optimized.sh all
```

smoke只测Q=KV=4096；all覆盖peer AC对比中尚未胜出的6个中大规格，包括Q4097/KV4096。该非对齐Q候选使用动态Q和静态KV特化，不能声称一个候选编译产物覆盖所有KV长度。短序列继续保留原版，不强行使用两内核方案。

先用seed42/43/44及标准随机输入核对peer的allclose(.05,.05)、shape、FP32类型及有限值，通过后才测性能；性能输入及msprof的2次预热、5次重复沿用peer基线。每规格同进程重新测peer原版、候选和cached AC。此脚本是初筛，未做多进程确认，不据单次结果替换默认实现。

输出在results/mha-split-kv目录：runner.log打印[split-kv]行，run/summary.json包含精度及耗时，生成的部分内核源码按规格保存。额外保存do_bench及其profiler源码，并记录覆盖完整两内核调用链的Event和wall辅助耗时。必须核对msprof是否合计两个内核，不能仅凭一个较小的msprof数值宣布超过AC。辅助计时不替代本次指定的peer方法。

本地验证了生成源码语法、KV分区及输出索引覆盖、LSE合并公式。当前无NPU，尚未验证DSL编译、设备精度或性能收益；存在拆分额外搬运和合并开销导致变慢的可能。


### 合并分块诊断

首轮S4096结果已存captures/20261201_splitkv_smoke/summary.json。9项精度通过；原版54.204微秒，split2为56.038、split4为62.308微秒，AC为42.915微秒。两候选均未采用。日志的Z3调度回退不能当作编译失败，也不能据此确定性能退化原因。

下一轮仅在S4096扫描合并分块16/32/64行，并分别测部分Attention和合并内核，完整两内核计时仍为主判据：

```bash
git pull --ff-only
bash run_optimized.sh merge-scan
```

输出components记录单独阶段耗时，isolated_sum_us仅供诊断；独立测量可能改变缓存与调度，不能用阶段和替代完整调用链耗时。所有候选继续先检查seed42/43/44精度。该扫描尚未NPU验证。


## 主Attention内核候选

合并扫描结果归档于captures/20261201_merge_scan/summary.json。21项精度记录通过，最佳split2_merge64为53.846微秒，原版54.660、AC42.979微秒；部分Attention自身约49.4微秒，继续只调合并无法达到当前AC耗时，因此暂停这条扫描。

下一轮使用单内核，保持peer cached及FP32输出：

```bash
git pull --ff-only
bash run_optimized.sh main-scan
```

先测S4096，生成两条候选：unitflag仅向原peer MHA的成对GEMM/dual_copy加入unit_flag_ctrl=3；gqa_core直接采用同一参考仓库固定17dfb9c的GQA核心，在单头二维输入下执行同一Attention计算。后者组合了Q常驻L0A、减少Softmax得分回写、延后正比例缩放以及unit flags等变化，不把组合收益归因于单项。

不改变默认基线测试文件或metadata模式。仍以seed42/43/44、allclose(.05,.05)检查精度，通过后使用peer的msprof2/5方法同机对比原版与AC，并保留Event/wall辅助计时。没有本轮NPU结果前不能认定支持unit flags或有性能收益。

成功后可使用main-all扩展到六个原先落后的中大规格；gqa_core本身只支持Q对齐，不参与Q4097场景，unitflag保留peer的动态Q/KV路径。生成源码随每个规格保存，参考GQA原文件及哈希位于operators/mha/peer_method/gqa_core。初筛结果仍需独立进程复测才能采用。


### GQA核心流水候选

S4096首轮主内核结果存于captures/20261201_main_scan/summary.json：9项精度通过，gqa_core为51.642微秒，较同轮peer原版54.492微秒减少约5.23%，AC仍为42.611微秒；仅unitflag为54.162微秒且Event/wall未同步改善，不认定稳定收益。默认基线未替换。

```bash
git pull --ff-only
bash run_optimized.sh pipeline-scan
```

本轮同测peer原版、gqa_core及3条逐步候选：流水级数3改2；再将K/V从3版本改2；再将S_ub从3版本改2。alpha继续保留3版本，不重试历史明显退化的alpha双版本配置。此处是对新的GQA组合核心重测，不能直接沿用旧BF16输出环境的小幅收益。

每条实现继续使用peer的msprof预热2、重复5；本轮同进程独立调用该测量3次，报告样本及其中位数，辅助Event/wall仍保留。它是初筛，非多进程确认。全部候选先检查seed42/43/44精度；不存在已经超过AC的结论。本地只验证配置改动和生成源码，NPU结果待执行。


### 当前候选的管线采集

流水扫描结果见captures/20261201_pipeline_scan/summary.json：15项精度检查通过，最快gqa_s2_kv2_s2buf为50.919微秒，较同轮原版54.058微秒减少5.81%，仍慢于AC42.671微秒。K/V双版本相对仅stages2无明确收益，S双版本的约0.4微秒差值仍需确认，不据单进程初筛替换默认实现。

下一步分别采集原版、当前候选和AC的Level1 PipeUtilization，先完成普通计时，再在独立profile阶段采集，profile耗时不代替普通msprof基准：

```bash
git pull --ff-only
bash run_optimized.sh profile-pipes
```

该入口只测S4096，先精度检查，通过后每侧预热30次，profiler wait1/warmup1/active3，每step调用10次，预期每侧采集30次。需要torch_npu的Level1/PipeUtilization接口；不静默降级到Level0。

请贴回[pipe-profile]汇总行和[main-kernel]行，或失败异常。run/q4096-kv4096/profile/pipe_summary.json保存按内核分组的CSV数值汇总，并保留全部原始CSV/trace。指标不存在时不能推断对应管线瓶颈。管线时间可以重叠，不能相加或用总耗时减某项推断空闲；聚合指标也不能代替精确时间线。


### 相邻KV块成组候选

最新采样留档captures/20261201_pipe_profile。普通msprof：peer54.152微秒、最佳候选51.041微秒、AC42.550微秒。Level1每侧30次，候选AIV Vector中位40.759微秒、AC21.987微秒；AIV MTE3为24.414和11.841微秒。聚合指标可重叠，且双方输出类型不同，不能直接由其差值推导优化收益或将全部MTE3时间视为最终输出写出。

下一轮不是跨核KV拆分，而是在单个内核内成组处理相邻的两个128列KV块：分别计算QK，针对合计256列更新一次在线Softmax统计；PV的两个128宽GEMM在FP32 L0C累加后只搬运一次结果，O更新一次。目标为减少统计更新、PV结果搬运和O向量更新次数，不减少应计算的注意力元素。

```bash
git pull --ff-only
bash run_optimized.sh group-scan
```

仅测试S4096，保留peer原版及当前最佳候选作对照，新增group2_s1/s2。两份概率NZ缓冲分别打包，避免改动128列NZ布局；S/P缓冲各保留单版本以控制UB空间，alpha仍保留3版本。首个PV GEMM清零累加器，第二个累加后由Fixpipe搬出，必须NPU验证同步及精度。KV要求静态且为256倍数，此初始候选不覆盖非对齐Q，也不支持手动调度。

继续使用FP32 TL输出、cached AC、同一msprof计时及3次采样中位数，所有候选通过seed42/43/44精度后才测性能。生成源码存于每个规格结果目录。本地只完成语法、索引和算法检查，没有NPU编译/精度/性能结果；可能因调度或资源约束失败，尚不替换基线。


### 当前状态与源码 时间线诊断

成组KV结果存captures/20261201_group_scan/summary.json：12项精度记录通过，group2_s1为65.241微秒、group2_s2为64.890微秒，明显慢于当前候选51.126及AC42.634微秒，均不采用。减少逻辑更新次数并没有转化为加速，可能涉及调度、缓冲复用或寄存器压力，当前没有足够证据确定原因。

暂停新增算法变体，采集原版与当前最佳TL的编译后源码及逐核管线时间线：

```bash
git pull --ff-only
bash run_timeline.sh
```

此命令依赖msprof op，使用Default,PipeTimeline、kernel-name=main_kernel、50次collector warmup及1次采集；不用MSTX，也不静默更换指标。先在collector外单独验证精度，再由采集子进程只执行一次目标内核。msprof返回0不等同于采集成功，导出器还检查子进程capture_succeeded、精度和非空trace。

这是诊断而非新的性能基准；本次仅采集两条TL，AC继续参照已经采集的Level1结果，避免FlashAttn与FlashAttnMetadata的名字匹配歧义。

成功后自动将kernel.cpp、候选Python源码、元数据、trace.json及所需CSV导出至captures/mha-timeline时间戳目录，末尾打印git add命令。请将该目录提交到Q4_test供离线分析：

```bash
# 使用脚本实际打印的目录：
git add captures/mha-timeline-<实际时间戳>
git commit -m "results: upload MHA pipe timeline"
git push
```

贴回EXPORTED/CODEGEN输出，并告知已推送；若失败提供完整异常。CODEGEN仅为源码字符串出现次数，不能视为动态指令数量，也不能据此确定性能关键路径。本地无NPU，本次只检查脚本及导出校验逻辑。


## 固定AscendC源码对照

已读取ba5162411c919e15fbabb28298e8b420c11ad905的host、Cube、Vector及VF源码。以下结论来自该固定版本，不是当前master的推测。

1. 按D=128、Q=KV=4096、无mask的host规则，AdjustSinnerAndSouter保持sOuter=64/sInner=128，CV比2时Cube M=128，对应config2；UpdateTilingKeyTemplateId选择DN模板。这是源码分支推导，尚未用本轮运行日志的tilingKey验证实际命中。
2. DN首个GEMM使用K作为左矩阵、Q作为右矩阵的转置，形成[KV,Q]方向的得分，Fixpipe的dualDstCtl=2按query列划分给两个Vector核。我们的TL使用[Q,KV]方向，向量lane沿KV，逐query横向归约。两者数学等价，但VF数据布局和归约方向不同。
3. DN Softmax从input+i*m加载不同KV位置的一组query，逐lane跨KV累计最大值与指数和；TL使用每行vcmax/vcadd。AC的优势线索是整条Cube输出布局、Vector统计和NZ概率搬运的配合，不能只把某个指令替换进去。
4. DN调度PRELOAD_N=2，以4个RunInfo槽交错当前任务MM1/Vec1与两任务之前MM2/Vec2；跨核flag和锁按缓冲槽配对。它不是把两块KV顺序塞进一次统计更新，不能用我们失败的group2试验否定这种流水。
5. DN Cube为L1 P配置3槽、Q配置2槽、KV配置4槽、L0C配置4槽，L0A/B使用双缓冲管理；Vector通信结果缓冲在D<=128时为4槽、概率输出2槽、max/sum/exp统计3槽。它与TL固定两套QK/PV缓冲不同，不能机械地把所有版本数改成同一数字。
6. Vec2首块直接复制PV结果，末块用FlashUpdateLastNew融合在线更新和最终除法，再按输出类型写出；中间块保留FP32状态。此前第一块特判在旧TL上曾退化，不因AC采用就认定TL照搬能获益。

最值得迁移的是DN得分布局和配套Softmax、PV数据路径，然后才是按任务错开的流水。这个改变需要核对当前TL的Fixpipe/dual_copy对列拆分的支持，不能把末端transpose或PyTorch转换混进计时。仍保留TL FP32输出和cached对照，不通过改成BF16输出来宣称达到当前目标。

源码路径均以固定提交为根：

- attention/flash_attn/op_host/fa_adjust_sinner_souter.h（51行起）：分块规则。
- attention/flash_attn/op_host/arch35/flash_attn_tiling.cpp（149行起、224行起）：config及DN路由。
- attention/flash_attn/op_kernel/arch35/flash_attn_block_cube_dn.h（289行起）：KQ方向GEMM和Fixpipe列拆分。
- attention/common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_dn.h（413行起）：DN在线Softmax VF。
- attention/flash_attn/op_kernel/flash_attn_kernel_dn.h（54行、433行起）：PRELOAD_N及任务交错。
- attention/flash_attn/op_kernel/arch35/flash_attn_block_vec_dn.h（532行起）：首/中/末块输出更新。

源码阅读没有产生新的NPU性能结果，也不能仅凭聚合计数证明全部8微秒差距来自布局。


## AC DN布局原型

按AC源码分析新增dn_candidate.py，默认基线文件不改。该原型迁移得分布局及归约方向，不宣称已经复现AC全部流水：

- 首个GEMM为KQ转置，L0C逻辑形状[KV,Q]，Fixpipe通过T.dual_copy([BC,BR]到[BC,BR/2])进行N方向拆分。
- Q常驻L0B，SIMD每lane对应一个query，跨KV循环累计max和sum，替代原TL逐query的横向vcmax/vcadd；跨循环寄存器显式使用S.alloc_var。
- 概率在UB按[KV,Q/2]写为BF16，再由TL的UB到L1路径完成ND/NZ转换，拼成P转置；PV用transpose_A=True得到正常[Q,D]，输出更新及FP32输出保持不变。首版尚未采用AC直接打包NZ的VF，存在额外转换开销。
- 沿用当前候选的stages2与缓冲配置，不在同一轮加入手动任务流水，也没有PyTorch数值拼接或输出转置。

```bash
git pull --ff-only
bash run_optimized.sh dn-scan
```

先在Q128/KV256非方阵场景对CPU FP32参考检查三个种子（relative L2<=0.01、max_abs<=0.02及shape/dtype/finite），通过后进入Q4096/KV4096，对照peer原版、当前最佳GQA核心和DN原型。正式规格继续沿用peer精度判据和cached AC、msprof2/5三次测量中位数，并保留Event/wall辅助计时。

贴回[dn-preflight]、[main-kernel]行；失败提供完整异常。结果目录包含生成的dn_query_lanes.py及编译成功时的.cpp，便于检查实际Fixpipe方向及ND/NZ转换。当前仅支持静态128对齐Q/KV、D128及正缩放；未声称动态规格或全部用例覆盖。

本地核对了固定TL API的N-split与transpose_A支持，验证了生成AST、常驻Q缓冲位置及非方阵数学等价性。由于没有NPU，设备DSL编译、精度和性能尚待执行；不能因参考AC就认为已经有收益或已经超过AC。


### DN直接NZ概率对照

首版DN结果存captures/20261201_dn_scan：3项非方阵CPU参考检查、9项正式精度记录通过，但DN64.437微秒慢于当前最佳51.096及AC42.442微秒，不采用。其概率UB为普通ND，尚未迁移AC的直接NZ生产；性能退化原因未由时间线证实。

下一轮保留该ND版本作为消融对照，另加dn_query_lanes_nz：vcvt后用uint32到uint16的vpack去掉间隔位，将64个query概率压紧，再用32字节块vsstb直接写compact NZ。NZ行距为BC+1，N方向dual-copy只复制BC个有效行，保留padding避免块间冲突。没有改变Softmax数学公式、精度、输出类型或metadata模式。

```bash
git pull --ff-only
bash run_optimized.sh dn-nz-scan
```

两条DN均先执行非方阵CPU参考检查，再与peer原版、当前最佳和cached AC同轮测量。请贴回[dn-preflight]、[dn-codegen]及[main-kernel]。源码计数用于查找转换线索，不是运行时指令数；是否确实消除独立ND/NZ阶段需结合生成C++确认。

当前仅通过本地NZ索引覆盖、生成AST及打包位模型检查，vpack/vsstb实际设备布局与性能待NPU验证。若直接NZ精度失败则立即停止，不绕过精度门槛。


### Q乘KV任务负载均衡候选

直接NZ数据归档captures/20261201_dn_nz_scan：非方阵6项及正式12项精度记录通过。DN ND版本63.982微秒，直接NZ版本51.380微秒，当前GQA候选51.077微秒，AC42.815微秒。直接NZ有效缩短该原型耗时，但没有超过AC或确立比当前最佳更快的msprof结果。

下一轮按实际可用AIC数量划分扁平的Q-tile/KV-block任务，使用DN直接NZ核心计算各段，再由独立TL内核按LSE合并跨核部分结果。区别于此前将所有Q统一切成2/4份的split-KV；此方案只在任务分界处切分KV，试图改善整Q任务在可用核数上不整除时的负载。

```bash
git pull --ff-only
bash run_optimized.sh stream-scan
```

先运行Q384/KV512并强制2核的小规格CPU参考验证，确保至少一个Q块跨核且合并正确。通过后测试Q4096/KV4096，自动读取cube_core_num，最多使用Q块数对应的核数；若实际是28核，1024个任务每核分配36/37个。若32核则原Q块已整除，不预设该方案有收益。

新增合并32/64行两候选，与peer、当前最佳、DN直接NZ和cached AC同轮比较。记录work_plans、完整两内核msprof/Event/wall，以及独立阶段耗时。额外合并、部分输出写出和每个Q片段流水启动成本可能抵消负载均衡收益；不能只看部分Attention或阶段和宣布成功。

请贴回[stream-k-plan]、[stream-k-preflight]及[main-kernel]或完整异常。生成源码及编译成功的C++存于结果目录。当前仅支持静态128对齐规格，仍为FP32 TL输出，无PyTorch数值回退。本地已验证任务无遗漏/重叠、合并索引与生成语法，NPU编译、精度和性能待测试。

### Stream-K三进程确认结果（2026-12-01）

设备实测结果已归档至[captures/20261201_stream_confirmation](captures/20261201_stream_confirmation)，包含用户粘贴的完整输出和解析JSON。测试代码提交387d575；Q=KV=4096、B=H=1、D=128、非因果，实际28 AIC，cached metadata，TL输出FP32、AC输出BF16。此处为peer测试约定，并非双方输出类型相同的比较。

| 独立进程 | 原版TL / us | Stream merge32 / us | Stream merge64 / us | AC / us | AC / merge64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 54.2570 | 35.0466 | 34.5762 | 42.6750 | 1.2342× |
| 2 | 54.3694 | 34.9764 | 34.4800 | 42.9662 | 1.2461× |
| 3 | 54.4778 | 35.0338 | 34.3986 | 43.0328 | 1.2510× |
| 三进程中位数 | 54.3694 | 35.0338 | 34.4800 | 42.9662 | 1.2461× |

每个表格计时值本身为同进程三次msprof测量的中位数；最后一行再对三个进程取中位数。merge64耗时较AC下降约19.8%，较原版TL下降约36.6%。merge32的三进程中位耗时对应AC/TL约1.2264×。

三进程共45条正式精度记录全部通过（每次5个TL实现×3个相同种子）；其中两个Stream候选合计18条，最大绝对误差不超过0.000465364。另有18条强制2核、Q384/KV512的CPU参考预检查全部通过，覆盖跨核合并，最大relative L2约0.001512、最大绝对误差约0.000519276。重复进程仍使用相同三个种子，不能计为新增独立输入种子。

完整partial+merge两内核的辅助Event计时：merge64为34.167–34.695 us，AC为41.184–41.868 us；wall计时分别为35.802–36.721 us、42.698–44.138 us，均支持整体调用更快的判断。独立阶段耗时之和仅供诊断，不替代完整链路测量。merge32在Event计时中仍略快于merge64，因此以当前指定的msprof方法选择merge64，不能认定其在所有计时口径下均更快。

结论：在上述单个规格和当前测试约定下，Stream-K已通过三独立进程复测，稳定超过当前AC基线。基线入口保持原版；优化实现位于operators/mha/peer_method/stream_kv.py，运行命令为bash run_optimized.sh stream-scan。尚未验证其他长度、动态非整块规格、32核设备或BF16同输出条件下的性能。

### 推广至其他规格

```bash
git pull --ff-only
bash run_optimized.sh stream-all
```

覆盖peer AC基线的全部8个规格：128×128、1024×1024、4096×4096、7168×7168、4097×4096、8192×16384、32768×32768、65536×65536。前7个静态对齐规格（不含4097×4096）同轮测原版TL、GQA流水候选、Stream merge32/64及cached AC；动态非整块4097×4096只测原版TL/AC，打印candidate-unsupported并将原因写入summary.json，不使用填充或回退冒充Stream结果。

每个规格均先做三个种子的正式精度检查，再以msprof 2/5设置测三次取中位数，同时保留完整链路Event/wall、部分内核/合并阶段诊断及work_plans。最开始仍执行强制2核跨界合并的CPU参考预检查。任何精度失败立即退出；已完成规格的summary.json会保留。仅筛查已验证的GQA流水候选及两个Stream版本，不编译之前淘汰的DN ND等候选。

请贴回全部main-kernel、candidate-unsupported行及异常。优先看7168×7168（56个Q块整除28核）、长序列和非方阵是否仍有收益，不预设4096的加速能推广。第一轮全规格筛查后，再针对有收益的规格做独立进程复测；本机没有NPU，目前仅完成生成代码和分区索引检查。

### 全规格首轮结果

用户回传的8条main-kernel记录保存在[captures/20261201_stream_all](captures/20261201_stream_all)，对应代码e4e5b8b。共87条TL正式精度记录全部通过，包含42条Stream精度记录；本次粘贴未包含CPU预检查输出。条件仍是28 AIC、cached、TL FP32输出/AC BF16输出。

| Q×KV | 原版TL / us | Stream64 / us | AC / us | AC/Stream64 | 本轮最优TL |
| --- | ---: | ---: | ---: | ---: | --- |
| 128×128 | 4.1222 | 5.9940 | 6.7856 | 1.1321× | 原版，AC/TL 1.6461× |
| 1024×1024 | 9.7498 | 11.8250 | 13.8922 | 1.1748× | 原版，AC/TL 1.4249× |
| 4096×4096 | 53.9746 | 34.6578 | 42.5078 | 1.2265× | Stream64 |
| 7168×7168 | 90.3516 | 87.2640 | 81.9134 | 0.9387× | GQA流水84.9152 us，仍慢于AC |
| 4097×4096 | 54.2890 | 不支持 | 43.1198 | — | 原版，仍慢于AC |
| 8192×16384 | 289.9622 | 199.2936 | 209.2198 | 1.0498× | Stream64 |
| 32768×32768 | 1874.4426 | 1499.5882 | 1546.0900 | 1.0310× | Stream64 |
| 65536×65536 | 7062.6670 | 5902.6170 | 6091.0902 | 1.0319× | Stream64 |

以上均为同一进程内三次msprof测量中位数，新增规格尚未完成三个独立进程确认。不能把小规格本来就领先AC算成Stream带来的收益：128和1024应优先原版，Stream增加合并成本且更慢。7168的Q块整除28核，Stream未超过AC或GQA候选，结果与负载均衡收益依赖分区不整除的解释一致，但不是对所有耗时来源的证明。

8192×16384及两个长序列的Stream64在Event和wall口径下也快于AC。65536场景msprof约5.903 ms，但Event约7.119 ms、wall约7.123 ms；AC对应6.091/7.508/7.511 ms。三种口径都领先，但绝对耗时差距明显，尚未定位原因，不将msprof数字当作完整调用的Event耗时。下一步重复stream-all三独立进程确认小幅收益，再决定按规格选择实现；动态非整块优化仍未覆盖。

### 统一策略实验入口（替代按规格挑选版本的计划）

用户要求全部规格采用统一规则，后续不建立按实测规格选原版/GQA/Stream的查找表。新增unified.py，全部规格采用DN＋直接NZ核心及固定64行合并配置。统一公式为Q块数ceil(Q/128)、核数min(Q块数,实际AIC)；完整Q块可均分时以单内核直接输出，否则将Q块×KV块任务均分到核并进行LSE合并。尾块使用部分输出缓冲和最终T.copy边界处理，不向短输出尾块执行完整dual_copy；该边界行为必须通过设备预检查，不宣称本机已验证DSL的实际越界保护。

第一版在Stream模式下仍合并所有Q块，尚未实现仅对跨核块启动稀疏合并。直出和Stream是同一核心的调度分支，不根据历史性能表切换算法；直出分支仍可能慢于原版，需要测量。非整块Q在本次调用按实际长度编译，不宣称一个动态编译产物覆盖多个Q长度。

```bash
git pull --ff-only
bash run_optimized.sh unified
```

先对Q/KV=128/256、384/512、257/512、321/512、4097/256执行CPU FP32参考预检查，各3个种子，覆盖直出、跨核、两种AIV尾部边界及4097尾块。前四项强制2核，最后一项强制28核；本轮目标仍是已知28核设备。任一编译或精度失败立即停止，不进行性能计时或回退。

预检查通过后测全部8个规格，每个规格只对照peer原版、dn_unified和cached AC。保留三种子正式精度门槛、msprof三次中位数、Event/wall及work_plan。请回传unified-preflight、unified-plan、main-kernel及完整异常。当前仅完成本地生成AST、28/32/2核分区索引和shell语法检查，尚无统一版本NPU实测结果；旧Stream结果不能作为此新版本的验证结果。

### 统一策略首轮设备结果

固定代码0ad7d25，用户回传结果归档[captures/20261201_unified](captures/20261201_unified)。15条CPU参考预检查全部通过，覆盖直出、跨核及尾块；8个正式规格共48条精度记录全部通过，其中统一候选24条、原版24条（均3种子）。该记录不包含独立的AC精度验证。统一候选没有不支持或数值回退规格。

| Q×KV | 统一分支 | 统一TL / us | AC / us | AC/TL |
| --- | --- | ---: | ---: | ---: |
| 128×128 | direct | 4.0750 | 6.5626 | 1.6105× |
| 1024×1024 | direct | 9.5128 | 13.5256 | 1.4218× |
| 4096×4096 | stream | 34.5282 | 42.6578 | 1.2354× |
| 7168×7168 | direct | 80.7086 | 82.4486 | 1.0216× |
| 4097×4096 | stream | 36.3354 | 42.9236 | 1.1813× |
| 8192×16384 | stream | 199.3550 | 209.2720 | 1.0497× |
| 32768×32768 | stream | 1499.7494 | 1550.2476 | 1.0337× |
| 65536×65536 | stream | 5903.3290 | 6125.1474 | 1.0376× |

首次全规格测试中，统一规则的8个规格均在msprof下领先AC，Event和wall方向一致。7168通过省去无必要的合并取得领先，4097尾块也完成设备精度及性能验证；尚未形成跨进程稳定性结论。条件仍为实际28 AIC、cached、TL FP32输出与AC BF16输出。65536的Event约7.043 ms、AC约7.468 ms，与表中msprof绝对耗时不同，原因尚未定位。

下一步保持算法及调度不变，执行三次独立进程bash run_optimized.sh unified，确认尤其7168及长序列约2%–4%的小幅收益。各进程内部三次msprof中位数不能替代三个独立进程；确认前不继续修改调度或混用旧候选结果。

### 统一策略独立进程复测

用户回传23条main-kernel记录后，补贴第一轮1024记录，完整24条归档[captures/20261201_unified_confirmation](captures/20261201_unified_confirmation)。全部8个规格各有3条独立进程记录；补贴数据保存为supplement_1024.json并插入summary.json，原始runner-pasted.txt保持不变。没有将前一节首轮结果混入本批以补齐记录，也没有将未提供的CPU预检查日志计入本批。

| Q×KV | 本批进程记录数 | TL耗时中位数 / us | AC耗时中位数 / us | 配对AC/TL中位数 | 配对比值范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| 128×128 | 3 | 4.0074 | 6.7452 | 1.6722× | 1.6519–1.6875× |
| 1024×1024 | 3 | 9.4508 | 13.7646 | 1.4564× | 1.4335–1.4651× |
| 4096×4096 | 3 | 34.4092 | 42.5596 | 1.2366× | 1.2311–1.2500× |
| 7168×7168 | 3 | 80.1110 | 82.7654 | 1.0294× | 1.0281–1.0331× |
| 4097×4096 | 3 | 36.3940 | 43.1366 | 1.1864× | 1.1780–1.1896× |
| 8192×16384 | 3 | 199.7066 | 209.6260 | 1.0496× | 1.0479–1.0515× |
| 32768×32768 | 3 | 1499.4032 | 1549.4668 | 1.0334× | 1.0333–1.0336× |
| 65536×65536 | 3 | 5902.6694 | 6091.4000 | 1.0320× | 1.0319–1.0377× |

比值先对每条记录配对计算再取中位数，不等同于两列耗时中位数相除。每条记录本身仍是同进程3次msprof中位数。本批144条正式精度记录全部通过，其中统一候选72条，原版72条，重复使用相同三个种子；不将其描述为144组独立随机输入。全部24条记录的统一候选在msprof、Event、wall下均领先AC。

在当前28 AIC、cached、TL FP32/AC BF16约定下，全部8个规格均取得本批三个进程的领先结果，三进程记录已补齐。统一公式和核心保持不变，未使用按规格实测择优表；尚不能推广为所有长度、32核或相同输出dtype下均领先。后续若继续优化，仅跨核块合并仍是未完成项，不影响当前版本结果归档。

### 单文件统一MHA算子

当前可单独复制使用的文件是[operators/mha/peer_method/mha_unified.py](operators/mha/peer_method/mha_unified.py)。所有Attention DSL、DN/NZ打包、任务分区、LSE合并及编译入口均在该文件内，不读取仓库内其他源码或manifest。仍需兼容的Ascend TileLang、PyTorch/torch_npu和CANN运行环境；它不是单个NPU kernel，Stream分支仍有两个kernel。

原unified.py保留为兼容导入，现有bash run_optimized.sh unified自动使用单文件。文件整合后在本机验证了嵌入DSL、build/preflight，以及全部8个规格和两种尾块、2/28/32核下生成的partial/merge AST与已验证版一致；没有本机NPU执行结果。

可直接导入编译一次并多次调用（Q/K/V为当前NPU上的BF16二维张量）：

```python
import torch
import torch_npu
from mha_unified import build

torch.npu.set_device(0)
q = torch.randn(4097, 128, device='npu', dtype=torch.bfloat16)
k = torch.randn(4096, 128, device='npu', dtype=torch.bfloat16)
v = torch.randn_like(k)
attention = build(q.shape[0], k.shape[0], './mha_generated')
y = attention(q, k, v)  # FP32 [4097, 128]
```

请把mha_unified.py放在Python可导入位置。build在计时前完成；换Q/KV规格需要重新build，重复相同规格时复用返回的可调用对象。生成的规格专用Python/C++保存在output_dir；不需要同时复制dn_candidate.py、stream_kv.py、split_kv.py或GQA源文件。

与本仓库实际参与对比的peer原版tests/test_mha.py相比：

| 项目 | 原版 | 单文件统一版 |
| --- | --- | --- |
| 数学语义 | softmax(QK转置/sqrt(128))V，非因果、无dropout | 相同 |
| 输入及输出 | BF16 Q/K/V、FP32输出 | 相同；AC对照仍输出BF16 |
| QK中间布局 | [Q,KV]，Fixpipe按M方向拆分 | [KV,Q]，计算KQ转置，Fixpipe按N方向拆分 |
| Softmax SIMD | 每query沿KV横向归约 | lane对应query，循环KV累积max/sum |
| 概率UB到L1 | 依赖ND/NZ搬运转换 | vcvt、vpack、vsstb直接生成compact NZ；P转置配合PV transpose_A |
| 流水及缓冲 | 原版三级流水/相应缓冲 | 两级流水，K/V和S两份缓冲，保留所需max/sum/alpha状态 |
| 核间调度 | 完整Q块为基本任务，4096时32个Q块由硬件分波执行 | 同一公式读取实际AIC，均分Q×KV任务；Q块可均分时单内核直接输出 |
| 分块结果合并 | 没有独立LSE合并 | Stream分支按LSE权重合并，固定64行；仍合并全部Q块 |
| 非整块Q | 原版动态Q编译路径 | ceil(Q/128)任务，尾块输出边界处理；按实际长度特化编译 |
| 特化约束 | 原版用例覆盖范围 | 当前统一版D=128、KV为128倍数；未实现causal、dropout或通用多头布局 |

单文件代码来自已完成三进程复测的统一版本整合，而非新一轮性能优化。性能数据及混合输出dtype的比较边界仍以本README上述复测记录为准。
### SIMD重复代码循环化（待NPU重新验证）

按用户要求，mha_unified.py中的四路maximum以及sum/probability/cast/NZ写入改为两个range(BC)循环：一个累计maximum，一个累计block_sum并写出概率。maximum、block_sum保留S.alloc_var以保证跨循环作用域。计算公式、NZ写入顺序、分区策略和输出类型不变，但FP32求和顺序由四路累计再归约变为串行累计，指令并行度也会变化；不能把之前四路版本的精度、耗时直接当作本版结果。

之前完成三进程验证的单文件四路版保存在提交6db492a。当前循环版仅完成本机源码及所有规格生成AST检查，需在NPU执行bash run_optimized.sh unified重新验证。脚本继续先执行CPU参考预检查，失败立即停止，再执行正式8规格精度和性能测量；本次不预设循环化能保持或改善性能。
### 循环版首轮结果：精度通过，性能退化

代码c46bb62的完整NPU输出及解析结果已保存于captures/20261201_unified_loop。15条CPU参考预检查与48条正式精度记录全部通过，8个规格编译完成。日志的non-affine loop nest为编译警告，本次没有造成编译失败，不能仅凭这些警告认定性能退化原因。

| Q×KV | 历史四路版中位数 / us | 本轮循环版 / us | 耗时变化 | 本轮AC/循环版 |
| --- | ---: | ---: | ---: | ---: |
| 128×128 | 4.0074 | 4.0842 | +1.92% | 1.6160× |
| 1024×1024 | 9.4508 | 9.6440 | +2.04% | 1.4073× |
| 4096×4096 | 34.4092 | 35.9596 | +4.51% | 1.1864× |
| 7168×7168 | 80.1110 | 84.3658 | +5.31% | 0.9779× |
| 4097×4096 | 36.3940 | 37.9446 | +4.26% | 1.1428× |
| 8192×16384 | 199.7066 | 215.1534 | +7.73% | 0.9730× |
| 32768×32768 | 1499.4032 | 1628.1318 | +8.59% | 0.9521× |
| 65536×65536 | 5902.6694 | 6429.8818 | +8.93% | 0.9526× |

四路版列为之前三个进程的中位数，循环版为本次一个进程内三次msprof中位数，不是同进程A/B。当前循环版不能沿用“全部规格超过AC”的结论。串行maximum/block_sum带来更长依赖链，是退化的合理解释，但需代码生成或流水分析才能确定贡献，不能由本次数据分离最大值循环与求和循环各自的影响。

本次保留用户要求的循环写法，不静默恢复四路版。已验证性能版本仍可在6db492a的mha_unified.py取得。兼顾源码简洁与原有性能的后续方向是用编译前的Python循环生成四条独立寄存器链，保留设备端四路累加和原求和顺序；直接给串行循环加unroll不能保证自动恢复独立累加链。
### 寄存器数组＋显式展开四路版（待NPU测量）

当前mha_unified.py将maximum和sums各分配为S.alloc_local((4,), accum_dtype)，初始化和每组4个KV行的更新均使用T.unroll(4, explicit=True)。设备逻辑恢复四条独立累计链，末尾按(0+1)+(2+3)的结构归约，与历史四路版求和次序一致，源码保留循环。NZ概率写入仍按KV行0到127的顺序。分区公式、合并配置及输出类型不变。work_plan新增softmax_impl=four_chain_register_array_unroll以区分版本。

本机检查了API源文件提供alloc_local/unroll、四路索引覆盖、各规格及尾块生成AST。寄存器数组实际是否被编译器标量化、展开后能否恢复历史性能，以及当前服务器分支能否编译，必须在NPU确认，不预先宣布恢复性能。执行git pull --ff-only后运行bash run_optimized.sh unified，回传unified-preflight/main-kernel及任何完整异常。先进行一轮筛查；若恢复性能再做三进程确认。
### 寄存器数组展开版设备结果：性能基本恢复

代码0eb131f的8条正式结果归档captures/20261201_unified_unroll。本批48条正式精度记录全部通过，其中统一候选24条；未提供本轮CPU预检查输出，不将其另计为已核对记录。全部8个规格在msprof、Event、wall下均领先本轮AC。

| Q×KV | 串行循环版 / us | 寄存器数组展开版 / us | 历史四路版 / us | 本轮AC/TL |
| --- | ---: | ---: | ---: | ---: |
| 128×128 | 4.0842 | 4.0038 | 4.0074 | 1.6969× |
| 1024×1024 | 9.6440 | 9.5174 | 9.4508 | 1.4292× |
| 4096×4096 | 35.9596 | 34.4164 | 34.4092 | 1.2643× |
| 7168×7168 | 84.3658 | 80.2210 | 80.1110 | 1.0248× |
| 4097×4096 | 37.9446 | 36.3384 | 36.3940 | 1.1821× |
| 8192×16384 | 215.1534 | 199.5384 | 199.7066 | 1.0499× |
| 32768×32768 | 1628.1318 | 1499.5866 | 1499.4032 | 1.0334× |
| 65536×65536 | 6429.8818 | 5902.3342 | 5902.6694 | 1.0320× |

当前展开版相较串行版耗时下降约1.3%–8.2%；长规格下降约7.3%–8.2%。与历史四路版耗时差异均在约0.71%以内，支持“性能基本恢复”的结论，不宣称新算法收益或显著优于历史四路版。当前版与串行版各为单进程数据，历史版为三个进程中位数，尚非同进程A/B，也未完成当前源码三进程复测。

本轮证明S.alloc_local＋T.unroll循环写法可以在保留四路状态的同时取得接近手写展开的性能，不应再将“使用循环”本身归为退化原因。实际标量化及指令调度仍需生成C++或指令证据，不能仅凭耗时宣称确定的寄存器分配。继续保留统一分区、cached及TL FP32/AC BF16比较条件。当前单文件主版本为mha_unified.py的寄存器数组展开写法，旧串行版只作历史消融记录。
### 以PR #3896当前head为原版的优化测试

按用户澄清，本次不修改或提交远端PR。2026-12-01核对PR #3896的head为dangyw18/tilelang的mha-dynamic分支，提交49a51226eb4068d5c0bf205cee886d2a7dcf0b05。原先pr3896/upstream固定的86dccfc历史快照和旧测试入口保持不变；当前head原文件另存operators/mha/pr3896/upstream_49a5122，source.json记录来源、固定提交和逐文件SHA256。

新优化文件为[operators/mha/pr3896/optimized_core.py](operators/mha/pr3896/optimized_core.py)，以该PR的core.py中的FwdTiling/flash_attention_fwd为起点迁移两级流水、K/V/S缓冲、DN KQ转置及PV转置、直接NZ概率生成、四路寄存器数组显式展开、统一分区与尾块合并。单文件含完整DSL和构建函数，不读取同事测试文件或GQA实现。optimization.patch为固定PR core.py到该优化文件的可审查差异，不表示已经推送或应直接合入PR。

```bash
cd /home/z30086261/Q4_test
git pull --ff-only
bash run_optimized.sh pr3896
```

该命令先核验PR原文件校验和，执行优化版CPU参考预检查，再测试全部8个规格。正式对照标签为pr3896_original（直接导入原PR core.py）、pr3896_optimized（PR派生优化版）和ascendc。继续采用当前cached AC、相同输入、msprof 2/5三次中位数及完整链路Event/wall。TL两方显式FP32输出；AC仍BF16。PR core.py的默认输出是BF16，PR MHA example本身显式选择FP32；这里按MHA example和已有测试口径选择FP32，不称为同输出dtype的AC比较。

精度同时检查shape/dtype/finite、已有allclose(atol=rtol=.05)，以及PR test_mha.py的max_abs/max_abs(reference)<.05（记录pr_relative_max）。summary新增tl_source和pr_original_over_optimized。正式AC独立精度验证仍不包含在本命令内。

PR原版4097规格使用动态Q/KV符号编译；优化版仍按实际长度特化，不宣称保留一次动态编译覆盖多个长度的能力。原始PR动态API在只读快照中原样保留，不用新优化文件替换旧core的全部外部契约。本轮只准备了PR派生版本并完成本地源码哈希、生成AST与既有调度/SIMD辅助函数一致性检查，尚无新NPU精度、编译或性能数据；之前peer对照的结果不能冒充本轮PR直接对照结果。

请回传unified-preflight、main-kernel行及完整异常。此前单文件mha_unified.py继续保留，但这轮应执行pr3896入口以确保真正测试PR直接原版和PR派生优化版。
### PR派生版首轮预检查修复

用户回传的首轮失败日志归档captures/20261201_pr3896_preflight_failure。df3c20c在Q128/KV256第一项预检查构建阶段抛出qk takes 7 positional arguments but 8 were given，未产生精度或性能结果。原因是迁移DN宏后调用处仍带原PR的Q_shared参数；原PR还在qk宏内部搬运Q，直接替换宏会漏掉常驻Q的加载。

修复同时移除qk调用处多余参数，并在main/main_with_lse每个Q块的GM到L1搬运后、KV流水前增加Q_shared到qk_b_l0的常驻加载。同步更新optimization.patch，原PR源文件未改。本机核对所有宏调用数量（包含kv_step别名）、所有规格/尾块生成AST以及Q加载位置，并核验原PR哈希；NPU编译和数值结果仍需重跑bash run_optimized.sh pr3896。不将先前GQA派生优化结果当作本轮PR派生版的设备验证。
### PR直接原版对照：修复后的首轮结果

代码868abfb结果已归档[captures/20261201_pr3896_optimized](captures/20261201_pr3896_optimized)。PR原版直接来自49a51226eb4068d5c0bf205cee886d2a7dcf0b05，测试输出标签明确区分pr3896_original和pr3896_optimized。全部8个规格的48条正式精度记录通过（两种TL各24条），其中最大PR相对误差指标约0.003697，低于0.05，同时通过allclose和shape/dtype/finite检查。本批没有贴回CPU预检查日志，不另外计数，也未增加独立AC精度验证。

| Q×KV | PR原版 / us | PR派生优化版 / us | AC / us | 原版/优化版 | AC/优化版 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128×128 | 4.1072 | 3.9546 | 6.7120 | 1.0386× | 1.6973× |
| 1024×1024 | 9.7254 | 9.4002 | 13.7700 | 1.0346× | 1.4649× |
| 4096×4096 | 54.4160 | 34.4924 | 42.9302 | 1.5776× | 1.2446× |
| 7168×7168 | 90.5390 | 80.6146 | 82.5108 | 1.1231× | 1.0235× |
| 4097×4096 | 53.8766 | 36.6290 | 42.6328 | 1.4709× | 1.1639× |
| 8192×16384 | 288.8084 | 201.0764 | 209.5188 | 1.4363× | 1.0420× |
| 32768×32768 | 1877.3624 | 1514.0590 | 1550.6540 | 1.2400× | 1.0242× |
| 65536×65536 | 7063.3888 | 5974.3636 | 6125.5668 | 1.1823× | 1.0253× |

本轮优化版在所有规格的msprof、Event和wall计时下均领先AC；与PR原版相比msprof全部更快，但128规格Event为优化版5.418 us、原版5.359 us，不能宣称所有计时口径都比PR原版更快。每个数字为本进程三次msprof测量中位数，当前PR派生源码尚未完成三进程复测，不沿用之前GQA派生统一版的稳定性证明。测试仍为28 AIC、cached、TL FP32输出/AC BF16输出；PR原版动态Q编译与优化版长度特化的区别仍存在。

后续保持当前PR派生源码不变，执行三次独立进程bash run_optimized.sh pr3896确认尤其约2%–4%的小幅收益。对外展示PR直接原版对照时，应引用本节数据和operators/mha/pr3896/optimized_core.py，而非旧peer对照报告。
### PR派生统一策略：三进程确认

代码868abfb的三次独立进程回传已齐全，结果归档[captures/20261201_pr3896_confirmation](captures/20261201_pr3896_confirmation)。本批24条main-kernel记录覆盖8个规格各3轮；144条正式精度记录全部通过，其中PR原版和优化版各72条，仍为重复使用三个种子，不是144组独立随机输入。最大PR相对误差指标约0.003697。预检查输出本批未提供，不另计数；AC独立精度仍未纳入。

| Q×KV | PR派生优化版中位耗时 / us | AC中位耗时 / us | 配对AC/优化版中位数 | 配对比值范围 | 配对PR原版/优化版中位数 |
| --- | ---: | ---: | ---: | --- | ---: |
| 128×128 | 4.0770 | 6.6920 | 1.6414× | 1.6254–1.6848× | 1.0011× |
| 1024×1024 | 9.4202 | 13.8946 | 1.4709× | 1.4642–1.4813× | 1.0334× |
| 4096×4096 | 34.6086 | 42.8316 | 1.2396× | 1.2289–1.2448× | 1.5722× |
| 7168×7168 | 79.9986 | 82.6744 | 1.0334× | 1.0134–1.0413× | 1.1320× |
| 4097×4096 | 36.5604 | 42.7244 | 1.1715× | 1.1666–1.1770× | 1.4776× |
| 8192×16384 | 201.0674 | 209.6732 | 1.0428× | 1.0407–1.0439× | 1.4335× |
| 32768×32768 | 1514.0694 | 1549.9650 | 1.0238× | 1.0235–1.0240× | 1.2401× |
| 65536×65536 | 5968.2720 | 6092.9710 | 1.0209× | 1.0206–1.0254× | 1.1835× |

各进程内计时仍是msprof 2/5三次测量中位数，表格再跨进程取中位数。加速比先在同进程配对计算，再取中位数，不是耗时中位数列直接相除。全部24条记录的优化版在msprof、Event和wall下均领先AC；128规格相较PR原版几乎持平，不能把领先AC都归因于优化。7168的最小优势仅约1.3%，保留实际范围，不声称具有大裕量。

结论：在当前28 AIC、cached metadata、BF16输入、TL FP32输出/AC BF16输出、非因果无dropout约定下，以PR #3896固定head直接源码为原版的统一优化策略，通过了全部8个已测规格的三进程精度与性能确认。没有修改远端PR，没有按规格查表择优；优化版仍按Q/KV长度特化，不保留原版一次动态编译覆盖多个长度的能力。当前应引用operators/mha/pr3896/optimized_core.py及本批数据，不混用此前GQA派生或串行循环版的报告。
### 最小改动探索（保留当前已验证版本）

用户要求保留当前PR派生统一版，另寻找相对PR尽量少的修改，使全部已测规格AC/TL>=1.0。optimized_core.py和既有三进程记录保持不动；新增minimal.py及minimal_patches下三份可审查补丁。暂未证明这些小补丁足够达标，也不称为全局最少修改。

第一组stages2仅将三级流水和K/V/S缓冲改为两级（7行删除+7行新增）；第二组stages2_flags再加入自动/手动路径的4个GEMM和4个对应Fixpipe调用的unit_flag_ctrl=3（15+15行）；第三组stages2_flags_qresident将Q的L1到L0A搬运从自动/手动KV循环搬到每个Q块开始（17+17行）。行数是修改的core.py补丁行数，不含测试工具。三组均不改PR Softmax数学/布局、PV布局、输出类型、动态长度检查、函数签名或新增合并内核。

```bash
cd /home/z30086261/Q4_test
git pull --ff-only
bash run_optimized.sh minimal
```

先对三个小改动候选执行Q128/KV256和动态Q257/KV512、三个种子的CPU参考检查，再进入全部8规格正式测量。保留当前优化版的原有预检查。正式同轮比较pr3896_original、pr3896_optimized、minimal_stages2、minimal_stages2_flags、minimal_stages2_flags_qresident和AC。精度、cached metadata、msprof三次中位数、完整链路Event/wall均沿用PR测试入口；TL输出FP32、AC输出BF16，不更改比较口径以达标。

每个候选输出core.py、changes.patch、diff_stats.json及编译后kernel.cpp，可核对真实改动。请回传minimal-preflight、minimal-diff、main-kernel及异常。按全8规格中最差AC/TL筛选是否达标，不能逐规格拼接三个候选；只有同一个候选覆盖全部规格后，再做独立进程复测。若均不达标，下一步才引入原布局下任务均衡或DN布局的必要改动，并继续做删减对照。

本机通过补丁生成数量、Python语法及原PR Softmax AST一致性检查；所有设备编译、精度与速度待测。保留动态接口是源码层面的能力，具体动态行为和迁移后的manual_schedule尚未做全覆盖设备验证。
### 小补丁首轮结果与保留PR布局的任务均衡实验

ca39265的8规格结果已归档captures/20261201_pr3896_minimal，120条正式精度记录全部通过。三个小补丁均未达到全规格AC/TL>=1。最强17行替换候选的AC/TL依次为128:1.6325、1024:1.3762、4096:0.8197、7168:0.9518、4097:0.8175、8192×16384:0.7640、32768:0.8800、65536:0.9261。故本轮不能交付为达标的最小版；已验证的optimized_core.py保持不变。

下一轮minimal-balanced在17行候选上只加统一任务分区和LSE合并，仍保留PR的QK/PV布局、逐行Softmax、直接NZ概率生产和输出更新，不引入DN转置、四路query-lane Softmax。与当前完整优化版相比，减少的是计算核心改写；新增分区和合并代码仍然计入整体改动，不再称为17行补丁，也不声称全局最少。

```bash
cd /home/z30086261/Q4_test
git pull --ff-only
bash run_optimized.sh minimal-balanced
```

同轮测试PR原版、当前已验证完整优化版、minimal_balanced和AC。先核验完整优化版预检查，再以minimal_balanced检查Q/KV=128/256、384/512、257/512、321/512（强制可用核上限2，各3个种子），覆盖直出、跨核和尾块。随后测全部8规格，保留全部精度门槛和原计时口径。若失败立即停止；回传minimal-preflight、main-kernel及异常。

minimal_balanced按同一公式在完整Q块可均分时直接输出，否则分配Q×KV任务并按LSE合并。此分支优化不承诺保留一次动态编译覆盖多个长度，按实际长度特化，新增这一能力变化也应计入最小改动取舍。原PR直接对照继续对4097使用动态符号。各生成目录保存core.py、changes.patch和C++；AST格式化会使文本diff行数膨胀，不将其直接作为算法改动规模。

本机验证所有8规格及尾块在2/28/32核下的生成AST、宏参数数量，并逐项确认Softmax AST仍与PR原版完全一致；无本地NPU测量。本轮目的是判断保留PR计算布局、只加任务均衡是否已经足够，尚未完成NPU达标验证。
### 保留PR布局＋均衡首轮结果与反向删减

82f2c00的8规格、72条正式精度记录全部通过，结果存captures/20261201_pr3896_minimal_balanced。本轮minimal_balanced的AC/TL依次为1.6528、1.3772、1.1758、0.9770、1.1189、0.9818、0.9555、0.9555（规格顺序同上表）。7168、8192×16384及两个长序列未达标。说明任务均衡可弥补4096/4097的大部分差距，但本候选还不足以替代完整优化版；不是对“任何保留PR布局的方法都不可能达标”的证明。

下一轮改为从已达标完整版本反向删除一个优化组：ablate_no_flags移除GEMM/Fixpipe的unit_flag_ctrl；ablate_stages3恢复PR三级流水及K/V/S三份缓冲；ablate_no_qresident将Q的L1到L0B搬运放回每次KV迭代。三组分别测量，不将不同候选在不同规格的最好值拼接，也不由单组删除推断多个组可以同时删除。当前optimized_core.py始终未修改。

```bash
cd /home/z30086261/Q4_test
git pull --ff-only
bash run_optimized.sh minimal-ablate
```

同轮比较原PR、完整优化版、三个删减候选和AC；各删减候选先执行与完整版本相同的CPU参考预检查，再测全部8规格的精度和性能。源码和C++保存在各ablate_*目录。预检查沿用unified-preflight前缀，各候选有独立目录；请回传main-kernel和完整异常。当前只通过本地生成AST及宏调用数量检查，未有删减版NPU结果。目标是在达标候选中继续删减及复测，而非声称已经找到全局最小补丁。
### 首轮反向删减：单项可过线，但裕量很小

de07c89的8规格反向删减数据归档captures/20261201_pr3896_ablate，120条正式精度记录全部通过。去掉标志的8规格最差AC/TL=1.000869（32768），取消Q常驻最差1.001640（32768）；这两组在Event/wall下也均领先AC。恢复三级流水及K/V/S三份缓冲的候选最差0.679415（65536），不采用该恢复组合；不能据此独立判断流水级数和缓冲数量各自贡献。

单项删除只有约0.09%/0.16%的最小msprof裕量，未独立进程复测，不应声称稳定达标。下一轮minimal-trim同轮复测两个单删候选，并增加ablate_no_flags_no_qresident，同时删除两项；不再重复测试明显退化的三级组合。两项单独通过不能推断同时删除会通过。

```bash
cd /home/z30086261/Q4_test
git pull --ff-only
bash run_optimized.sh minimal-trim
```

完整已验证版本仍不修改。所有候选继续执行CPU预检查、全部8规格精度及msprof/Event/wall，回传main-kernel及异常。组合删除通过后才选定同一候选做三进程复测；若组合失败则只能从单删候选继续验证或保留更大裕量的完整版本。目前未证明全局最小修改，组合版也尚无NPU结果。
### 组合删减结果：不可同时删除，单删需独立复测

656a8ee回传归档captures/20261201_pr3896_trim；8个规格、120条正式精度记录全部通过。组合去掉标志和Q常驻的AC/TL依次为1.6516、1.3622、1.1852、1.0098、1.1286、1.0149、0.99594、0.99645；最后两个长规格未达1，故不采用此组合。去标志版最差1.000196（65536），取消Q常驻版最差1.002122（32768）；两个单删候选本轮全部msprof过线，但约0.02%/0.21%的最小优势可能被波动抵消。

下一轮minimal-confirm仅测两个单删候选，保留PR原版及完整优化版同轮对照，不重复已失败的组合及三级流水候选。独立进程复测命令：

```bash
git pull --ff-only
(
  set -e
  for rep in 1 2 3; do
    bash run_optimized.sh minimal-confirm
  done
)
```

回传24条main-kernel记录。根据同一候选在全部规格及每轮的配对AC/TL判断，不按规格或轮次择优；若单轮跌破1则不能称为稳定全规格达标。当前完整优化版保持不动。尚未锁定新的精简交付版本，未证明全局最少修改。
### 合并kernel改为直接DSL

按用户要求，当前PR派生optimized_core.py移除generated_merge_source及merge_tree，新增直接定义的merge_program(q_len, work, rows=64)。build_candidates直接tilelang.compile(merge_program(...))；合并kernel不再拼接Python字符串，不再由AST重写输入索引。固定两路合并与当前每个Q块最多两个所属核的分区规则一致，不再暴露历史通用splits=4生成模板。LSE权重、两段128维输出、尾块T.copy、存储布局及64行配置均不变。

本机对10组Q/KV规格、2/28/32核、16/32/64行共90种配置，将新DSL进行编译前常量特化并规范化变量别名，与旧merge_tree生成的AST逐项比较，合并索引、Buffer形状、搬运和SIMD算术均一致。Attention核心flash_attention_fwd、partial_tree及plan的AST保持不变。此检查不能替代NPU DSL编译和运行。

部分Attention仍通过AST构造，未宣称本文件完全取消源码生成；本次范围只针对用户指出的合并kernel。旧peer_method下历史实验生成器不改。minimal.py中的历史均衡实验引用同步切换至直接DSL，避免遗留导入失效；删减实验仍按用户要求停止，不需运行。

上一版已验证源码可从提交2b0db52中的optimized_core.py取得；旧三进程报告不自动视作直接DSL新版验证结果。当前构建的work_plan新增merge_impl=direct_dsl以区分。NPU重新验证命令：git pull --ff-only，然后bash run_optimized.sh pr3896。会先检查CPU参考预验证，覆盖跨核和尾块，再测全部8规格精度及完整两kernel性能；请回传unified-preflight/main-kernel及异常。
### 直接DSL合并版首轮设备验证

000d19d的8条正式结果归档captures/20261201_pr3896_direct_dsl，work_plan均记录merge_impl=direct_dsl（direct分支本身不启动合并kernel）。48条正式精度记录全部通过，含PR相对误差判据；本批未附CPU预检查输出，不另计数。全部规格在msprof、Event和wall下均领先AC。

| Q×KV | 优化版 / us | AC / us | AC/优化版 |
| --- | ---: | ---: | ---: |
| 128×128 | 3.9742 | 6.5500 | 1.6481× |
| 1024×1024 | 9.4358 | 13.6772 | 1.4495× |
| 4096×4096 | 34.4788 | 42.9084 | 1.2445× |
| 7168×7168 | 80.9910 | 82.0876 | 1.0135× |
| 4097×4096 | 36.6740 | 42.8664 | 1.1688× |
| 8192×16384 | 201.1970 | 209.9244 | 1.0434× |
| 32768×32768 | 1513.2476 | 1546.1674 | 1.0218× |
| 65536×65536 | 5969.0676 | 6102.8458 | 1.0224× |

五个实际使用合并kernel的Stream规格，相比此前生成源码版三进程耗时中位数，差异均在约0.4%以内，支持本次直接DSL重写未造成明显性能退化。7168本轮变化发生在无需合并的direct路径，不能归因于新合并kernel。新版本本批仅一进程，不称为已独立三进程复验；旧报告仍指旧生成源码版。

当前正式源码继续为operators/mha/pr3896/optimized_core.py，保留直接DSL合并。适用条件仍为28 AIC、cached、TL FP32输出/AC BF16输出、长度特化、非因果无dropout；没有变更测试口径以过线。本机AST等价性及本轮NPU精度/性能结果共同支撑保留该改写，不继续已取消的最小删减实验。
### 规范性清理第一轮（待NPU复测）

本轮先清理接口与冗余，不重构Attention AST构建。optimized_core.py移除重复math导入，按100列格式化；删除Softmax中无用old_m_ub/row_sum_ub参数、kv_auto中无用Q_shared及其透传；删除完全未使用的old_m_ub分配与直出分支的无用scratch。LSE分支仍需要的临时缓冲明确命名为lse_ub。去掉已经失效的allow_q_tail转换，增加partial_tree预期mt首语句及pipeline/输出改写数量检查，结构不符就报错。

主机侧assert改为明确ValueError/TypeError，校验正整数规格、KV对齐、有效block数量与正有限scale等，检查不依赖Python优化开关。build()说明其为正式FP32、D128、非因果无dropout、长度特化入口；flash_attention_fwd为底层DSL构建器，继承的cast/LSE路径不代表已通过完整对外能力验证。增加最多两个所属核的分区性质说明，NZ步长表达式加显式括号。

本机规范化比较：去除明确冗余参数/缓冲后，全部计算宏及main/main_with_lse AST与前版相同；30组规格/核数组合生成语法及宏调用数量检查通过，非法规格校验通过。Black格式化及Ruff导入/重复/未使用导入检查通过。历史已停止的ablate工具改用AST定位，避免源码排版清理后旧字符串匹配失效；这不是重新启用删减实验。

前版已验证源码保留在7c965ce。本轮删除缓冲仍可能影响编译布局，不能仅凭AST比较保证性能；请执行git pull --ff-only及bash run_optimized.sh pr3896复测。回传main-kernel或异常。设备精度和性能通过后再独立处理部分Attention构建的AST去除，不将两轮重构混在一起，也不声称本轮已全部消除AST。
### 规范清理版回归与全直接DSL重构

1c1d326清理版的8规格回传归档captures/20261201_pr3896_cleanup。48条正式精度记录全部通过，AC/优化版依次为1.6382、1.4513、1.2296、1.0147、1.1524、1.0439、1.0241、1.0203，全部msprof过线。本批仅1进程，没有额外贴回预检查记录，不将本批作为三进程证明。

在第一轮清理通过后，第二轮将部分Attention构建改为直接DSL：flash_attention_fwd新增内部partition参数，直接定义main_partial；主机校验分区后捕获cores/slots/tasks等整数，kernel直接执行原来的任务分界、Q加载、KV循环及部分O/LSE写出。build_candidates直接调用flash_attention_fwd(...,partition=work)编译，不再读取自身文件、提取AST、拼接Python源码、写出再动态导入模块。candidate_tree、partial_tree、PREAMBLE和ast/hashlib/importlib/sys生成链路已从当前算子文件移除，普通TileLang到C++编译当然仍保留。

原有计算宏、main直出及main_with_lse低层路径不变；新增main_partial独立表达部分计算。对10组规格（含尾块）×2/28/32核共30个分区，编译前常量特化后的main_partial AST与前版partial_tree生成kernel完全一致（仅函数名规范化）。所有原计算宏与两条旧设备路径AST亦相同。Black、Ruff检查通过。这些静态检查不能替代设备验证。

work_plan新增attention_impl=direct_dsl，与已有merge_impl=direct_dsl共同标记全直接DSL版本。output_dir现在输出work_plan.json及编译器生成C++，不再输出动态生成的dn_unified.py；完整可读源码就是optimized_core.py。旧实验工具做兼容性修补，但最小删减实验仍停止。第一轮已验证清理版可在提交1c1d326取得；本次新DSL尚无NPU实测，下一步执行git pull --ff-only后bash run_optimized.sh pr3896，贴回main-kernel或完整异常。
### 全直接DSL版首轮设备回归通过

6326a88的8规格结果已归档[captures/20261201_pr3896_all_direct_dsl](captures/20261201_pr3896_all_direct_dsl)。48条正式精度记录全部通过，同时满足PR相对误差指标；本批没有附CPU预检查输出，不另计数。全部work_plan标记attention_impl=direct_dsl、merge_impl=direct_dsl，确认测量已切换至全直接DSL源码。

| Q×KV | 优化版 / us | AC / us | AC/优化版 |
| --- | ---: | ---: | ---: |
| 128×128 | 3.9682 | 6.7800 | 1.7086× |
| 1024×1024 | 9.4288 | 13.8888 | 1.4730× |
| 4096×4096 | 34.3374 | 42.7568 | 1.2452× |
| 7168×7168 | 79.8352 | 82.5092 | 1.0335× |
| 4097×4096 | 36.8088 | 42.4892 | 1.1543× |
| 8192×16384 | 201.3532 | 210.1112 | 1.0435× |
| 32768×32768 | 1512.8946 | 1546.3698 | 1.0221× |
| 65536×65536 | 5970.1224 | 6102.7488 | 1.0222× |

全部8规格在msprof、Event和wall计时下均领先AC。与前一轮1c1d326清理版单进程数据比较，未见明显性能退化；该历史比较不是同进程A/B，也不宣称性能改善来自本次重构。当前版仅完成本批一个进程，不沿用旧源码三进程报告作为新版三进程验证。

规范性整理的两阶段设备回归现均通过：第一轮清理接口/冗余，第二轮移除活跃算子的AST和动态源码导入。当前交付文件保持operators/mha/pr3896/optimized_core.py；测试入口仍是bash run_optimized.sh pr3896。测试条件仍限定28 AIC、cached、BF16输入、TL FP32输出/AC BF16输出、非因果无dropout及按长度特化。未重新启动已取消的最小删减实验，也不改变原PR快照。
### 自动识别当前NPU核数与主机侧计划校验

当前正式调度和预检查统一调用device_core_count()：使用torch.npu.current_device()选择当前逻辑设备，读取get_device_properties(...).cube_core_num。这里是当前卡/实例可用Cube核数，不是多卡求和，不计入AIV，也不假定满配32核。无法取得正核数时明确报错，不静默猜测核数。

预检查的小规格用min(2,实际核数)，最后一项按实际核数生成非整块Q和KV256分区，确保多核情况下有跨核归并。28核仍用Q4097/KV256，32核用Q4609/KV256；对其他核数若恰好整除则调整Q块数，避免最后一项退化为无跨核分界。单核设备正常检查直出与尾块，但明确报告无法验证跨核合并。

validate_plan()统一在partitioned attention与merge_program入口校验Q块数、KV块数、总任务、核数、槽位、最大任务数及可用核数。merge_program(257, plan(128,128,1))现会在构建DSL前报错。部分Attention还单独检查输入KV长度是否与分区一致，rows限制为受支持整数配置。

本机检查了1/2/3/5/8/14/16/28/32/64核的预检查计划、多核分界覆盖、错误字段/不匹配Q拒绝，以及mock当前设备编号2时读取的确是设备2。全部计算宏与直出、LSE、partial、merge kernel AST保持原样，Black和Ruff检查通过。并未测量新性能，也未重构三条路径的缓冲重复部分。

服务器可先做设备识别和预检查，避免为仅主机侧改动重复全套性能测试：

```bash
git pull --ff-only
python - <<'PY'
import torch_npu
from operators.mha.pr3896.optimized_core import device_core_count, preflight
print('Available AIC:', device_core_count())
preflight('results/mha-auto-cores')
PY
```

在原zwh/CANN环境下执行；完整比较入口bash run_optimized.sh pr3896保持不变。当前仅新增主机校验和设备识别，先前48条全直接DSL设备结果保留其原提交记录，不冒充本次设备验证。
### 移除正式路径的实验残留（2026-12-02）

当前optimized_core.py只保留正式build()入口及其FP32 direct/partial->merge实现。内部构建器改名_attention_program，仅接收固定规格构建所需的num_blocks/partition；移除manual_schedule、可变输出dtype、custom scale、FwdTiling等未使用的继承接口，删除finalize_cast和独立main_with_lse，删除partial中的不可达cast分支及kv_step别名。原PR只读快照仍保留原始接口，未修改。

正式benchmark移至pr3896/bench_current.py，保留原精度输入、PR原版导入、AC cached metadata、msprof 2/5三次中位数、Event/wall和部分阶段诊断，不包含minimal/ablate等实验选项。主机侧自动核数及预检查仍保留；预检查中的受控核数用于验证跨核合并，不属于可删的实验分支。

run_optimized.sh现在只支持pr3896/all/smoke；默认pr3896为全部8规格，run.sh和run_matrix.sh也转发到该正式入口。旧根dispatcher保存到operators/mha/history/run_experiments.sh并明确禁止运行。旧支持源码和所有结果保留原位置防止历史链接失效，但不被正式runner导入；仅可按历史记录的Git提交复现，不承诺旧实验与精简算子接口兼容。

本机比较了保留的所有计算宏及main/main_partial/merge：去掉不可达cast分支和别名后与前版AST一致；宏参数数量检查通过。新benchmark的精度种子循环、完整msprof/Event/wall计时循环与旧PR正式路径AST一致。Shell语法、Black和Ruff检查通过；旧模式通过根入口会明确拒绝。本轮不更改数学或性能口径，但由于DSL和runner均有整理，仍应在NPU跑bash run_optimized.sh pr3896确认。先前已验证版保留在4c4344a，不能将其结果冒充本次回归结果。
### 正式入口及残留分支清理后回归（2026-12-02）

5637072的8条正式记录已归档[captures/20261202_pr3896_formal_cleanup](captures/20261202_pr3896_formal_cleanup)。只包含pr3896_original、pr3896_optimized和ascendc三个计时标签，没有实验候选。48条正式精度记录全部通过，满足PR相对误差、allclose及shape/dtype/finite要求；本批未附预检查日志，不另计数。

| Q×KV | 优化版 / us | AC / us | AC/优化版 |
| --- | ---: | ---: | ---: |
| 128×128 | 3.9968 | 6.5600 | 1.6413× |
| 1024×1024 | 9.4256 | 13.9818 | 1.4834× |
| 4096×4096 | 34.5340 | 42.8800 | 1.2417× |
| 7168×7168 | 80.7628 | 82.0780 | 1.0163× |
| 4097×4096 | 36.8346 | 42.8484 | 1.1633× |
| 8192×16384 | 200.9116 | 209.5140 | 1.0428× |
| 32768×32768 | 1514.3468 | 1550.0494 | 1.0236× |
| 65536×65536 | 5972.1764 | 6125.8442 | 1.0257× |

全部规格在msprof、Event和wall下均领先AC；本轮为单进程回归，不视作新源码三进程确认。精简后的FP32 direct/partial->merge路径及独立正式runner已通过本轮设备回归，当前正式源码继续为operators/mha/pr3896/optimized_core.py，运行bash run_optimized.sh pr3896。条件仍为实际28 AIC、cached、BF16输入、TL FP32输出/AC BF16输出、非因果无dropout及长度特化；本次未增加独立AC数值验证。
### 删除preflight（2026-12-02）

按用户要求，当前正式算子移除preflight()及preflight_cases()，正式bench_current.py移除相应导入和调用。仅供预检查使用的force_cores参数及forced_preflight_cores日志字段同步删除；正式调度继续自动读取当前NPU可用Cube核数。

bash run_optimized.sh pr3896现在直接进入8规格正式精度及性能测试，仍保留三个种子、shape/dtype/finite、allclose和PR相对误差判据。本文之前的preflight命令仅为历史记录，已不适用于当前源码；历史结果不删除。归档实验中的旧接口不作为当前支持入口。

本机AST对比确认Attention/merge DSL、分区校验、自动核数识别以及正式精度/计时循环均未改变，Black和Ruff检查通过。本次没有新NPU性能数据，最新设备结果仍对应5637072，不另要求为删除预检查重测计算性能。
### 构建入口合并（2026-12-02）

按用户要求删除build_candidates及单元素dn_unified字典包装，build(q_len,kv_len,output_dir)现在直接完成自动核数识别、分区、编译、导出，并返回run。正式bench_current.py同步直接调用build()；对外仍用attention=build(...)然后attention(q,k,v)。run.partial/run.merge/run.work_plan仍供阶段计时和报告使用，未改动。

本机AST比较确认构建函数仅改变函数名、接口说明和最终返回形式，其余构建步骤相同；其他全部函数AST保持原样。Black和Ruff检查通过。本次没有新的NPU性能数据，也不将历史数据标记为此次重新测量。归档旧实验的build_candidates引用不作为当前支持入口，不继续维护该已取消实验API。
### 恢复PR原有配置与函数书写结构

按用户要求减少与PR无关的源码差异，恢复@dataclass(frozen=True) FwdTiling及flash_attention_fwd名称，恢复tiling=tiling or FwdTiling()和BR/BC/PIPELINE_STAGES从配置展开的写法。num_stages默认保持已验证的2，不恢复会退化的3；当前支持配置明确校验为128/128/2。

函数保留head_dim、out_dtype、softmax_scale、num_blocks、tiling等与PR对应的有效参数，partition用于当前部分计算路径；不重新引入已移除的manual_schedule、return_lse和cast分支。默认out_dtype为当前正式路径的float32，区别于PR底层默认bfloat16；PR的MHA example本身也是显式float32。head_dim当前仅128，其他输出类型明确拒绝，非默认正有限scale未做新的设备覆盖验证。

本机检查全部设备宏及main/main_partial AST与前版相同；通过轻量DSL占位检查验证全部8规格默认配置的路径、输入形状和FP32输出保持一致，不支持的tiling会报错。Black/Ruff通过。此次是配置和接口形式调整，不声称增加性能，也没有新NPU测量；build()及正式benchmark的调用方式不变。
### 对照PR进一步减少无关差异

以49a5122原版逐函数检查，accumulate_output、init_m_l、clear_O_ub、finalize_fp32、store_lse的AST与PR相同，恢复/保留其原始写法。配置展开注释、VL注释恢复原文，删除PR没有且与计算无关的额外builder说明，不再对未修改区域做全文件排版。完整模块AST去除文档字符串后与76988cf一致，Ruff通过，无需因本次纯注释/说明调整重复NPU测量。

当前与PR的剩余差异按以下原因说明，避免将优化、校验及功能收敛混为一谈：

| 修改区域 | 保留修改的原因 |
| --- | --- |
| FwdTiling.num_stages及K/V/S缓冲 | 当前设备上已验证两级流水及对应缓冲优于原配置 |
| qk、pv及相关缓冲布局 | DN转置布局及对应GEMM/搬运，Q常驻L0B，减少重复搬运 |
| softmax、pack_p | query-lane归约与转置概率NZ布局，四路独立累计保留指令并行机会 |
| main_partial、merge_program、plan、build | 实际核数下均衡任务、保存和合并部分结果，提供统一可调用入口 |
| device_core_count、validate_plan及显式异常 | 自动适配核数，防止无效分区和不支持配置进入kernel |
| 删除cast/manual/独立LSE输出及冗余参数 | 用户此前要求收敛正式FP32功能、删除残留；不是获得性能的必要条件 |

最后一组是功能清理导致的源码差异；若以后要求“纯性能最小补丁”，可单独从PR重新派生并保留原有未用分支，而不是将它描述为性能必须。本轮遵循此前删除残留的决定，未恢复这些分支。所有新增功能保持单文件，未为了缩小单文件diff而将实际改动藏到其他模块。原PR快照保持不变。
### 按PR保留cast、手动调度及完整LSE路径

用户将减少PR差异置于优先位置，当前恢复manual_schedule=False、return_lse=False、底层out_dtype=bfloat16默认值，以及原版finalize_cast宏、kv_manual Stage结构、kv_step选择和main_with_lse输出路径。stage顺序沿用PR，但手动路径的K/Q/V/P搬运和GEMM操作数必须适配当前DN布局及Q常驻，不能原样使用旧[Q,KV]操作数。main、main_with_lse按原版输出类型分支调用finalize_cast或finalize_fp32，未新增独立转换kernel。

正式build()显式指定out_dtype=float32、自动调度，以及Stream时return_lse=True；保留当前已验证口径，不因恢复底层BF16默认值改变性能对比。新partition路径限定自动调度及FP32部分结果，保留的手动功能用于非partition的PR风格完整Attention路径，未声称手动支持新增跨核分区。FwdTiling仍为128/128/2，不恢复原三级配置。

本机确认原finalize_cast AST一致，3种输出dtype×自动/手动×是否LSE共12种主机分支选择及宏参数数量检查通过；正式FP32自动main/partial计算AST与a4ce2f4一致（只规范化静态cast分支及kv_step别名）。这些只是主机/语法检查，恢复的cast、manual、完整LSE路径尚未重新做设备编译和精度验证，不能沿用FP32自动结果证明这些路径可用。

正式入口回归执行git pull --ff-only及bash run_optimized.sh pr3896。保留功能的独立小规模验证命令如下（不属于自动preflight，不增加正式计时范围）：

```bash
python - <<'PY'
import math
import torch
import torch_npu
import tilelang
from operators.mha.pr3896.optimized_core import flash_attention_fwd

torch.npu.set_device(0)
torch.manual_seed(42)
cpu = [torch.randn(n, 128, dtype=torch.bfloat16) for n in (128, 256, 256)]
q, k, v = [x.npu() for x in cpu]
scores = cpu[0].float() @ cpu[1].float().T / math.sqrt(128)
ref = scores.softmax(-1) @ cpu[2].float()
ref_lse = scores.logsumexp(-1)
for dtype in ('float32', 'bfloat16', 'float16'):
    for manual in (False, True):
        for with_lse in (False, True):
            program = flash_attention_fwd(128, 256, out_dtype=dtype,
                manual_schedule=manual, return_lse=with_lse)
            kernel = tilelang.compile(program, out_idx=[-2, -1] if with_lse else -1,
                pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
            result = kernel(q, k, v)
            torch.npu.synchronize()
            out, lse = result if with_lse else (result, None)
            delta = out.cpu().float() - ref
            rel = delta.norm().item() / max(ref.norm().item(), 1e-30)
            maximum = delta.abs().max().item()
            assert out.dtype == getattr(torch, dtype) and out.shape == q.shape
            assert torch.isfinite(out).all() and rel <= .01 and maximum <= .02
            if with_lse:
                assert lse.shape == ref_lse.shape and lse.dtype == torch.float32
                assert torch.isfinite(lse).all()
                assert (lse.cpu() - ref_lse).abs().max().item() <= .02
            print('[pr-compat]', dtype, manual, with_lse, rel, maximum, 'PASS', flush=True)
PY
```

如手动Stage编译失败或精度不通过，提供完整异常；当前尚未声称这些恢复路径已经完成NPU验证。
### 保留PR兼容路径后的正式回归（2026-12-02）

be6ebed回传归档[captures/20261202_pr3896_retained_paths](captures/20261202_pr3896_retained_paths)。全部8规格、48条正式精度记录通过，且msprof、Event、wall三种计时下均领先AC。此次正式build显式选择FP32自动路径，不能证明恢复的cast、manual、完整LSE路径已经验证；本批没有pr-compat行，兼容性验证仍待执行。

| Q×KV | PR原版 / us | 优化版 / us | AC / us | AC/优化版 |
| --- | ---: | ---: | ---: | ---: |
| 128×128 | 4.1394 | 3.9786 | 6.6448 | 1.6701× |
| 1024×1024 | 9.7330 | 9.4768 | 13.7758 | 1.4536× |
| 4096×4096 | 54.6500 | 34.7380 | 42.5642 | 1.2253× |
| 7168×7168 | 90.3860 | 80.7042 | 82.6780 | 1.0245× |
| 4097×4096 | 53.9964 | 36.7198 | 42.7386 | 1.1639× |
| 8192×16384 | 287.2568 | 201.2954 | 209.0704 | 1.0386× |
| 32768×32768 | 1878.4886 | 1515.0256 | 1548.6990 | 1.0222× |
| 65536×65536 | 7073.9138 | 5980.5966 | 6122.3008 | 1.0237× |

当前FP32自动正式路径完成本批单进程回归，不宣称三进程复验。测试范围仍是28 AIC、cached、TL FP32输出/AC BF16输出、非因果无dropout及长度特化。当前保留PR兼容代码以减少源码差异，后续应单独运行上节12组合验证命令，并提供pr-compat或异常。