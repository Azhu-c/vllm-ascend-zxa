# DyntraLB 普通压测 · 原脚本配置修订版

基于 [DyntraLB/scripts](https://github.com/Ydr-pku/DyntraLB/tree/663398fa5076be6bd595883faa1d5ef0693d0196/scripts) 中的普通 8P8D 启动脚本。按项目内 vLLM-Ascend `82dfcc8` 的 envs.py、core/dyntra_lb_config.py、core/kv_blocks_routing.py、patch/platform/patch_balance_route.py 核对。包中没有改动或安装后端。只替换脚本不会给旧版后端添加这些功能。

## 仓库中的运行方式

从仓库根目录执行 `cd benchmarks/dyntra_lb/scripts`。这个目录保留了原包的文件名和相对路径。默认使用本机回环地址、`/data/Qwen3-30B-A3B` 和随附的 `rollout_tail.jsonl`。按单机网络环境设置 `HOST_IP`。脚本沿用已激活的 Python 环境，也可通过 `VLLM_ROOT` 和 `ASCEND_ROOT` 指定源码或安装目录。

原版 `dynam` 模式使用 110000 的上下文长度。对于最大上下文为 40960 的 Qwen3-30B-A3B，可先执行 `export DYNAM_MAX_MODEL_LEN=36848`，与 Prefill 端保持一致。切换至支持长上下文的模型时可按需覆盖。

从后端提交 `40bf0d9` 起，KV 路由根据各 rank 的逻辑块负载分发。可选的 `kv_blocks_headroom` 只影响调度器的预取、准入和换入换出。随附的脚本沿用原包设置，默认未配置该项。

## 使用哪份包

- 已有原版 scripts/，只需要 Decoder 配置时，备份后对照替换三个 `run_vllm_serve_8p8d_asyncSched_d_*.sh`。有自定义 IP、模型或 HCCL 参数时可只合并开关和 additional-config。使用旧版主控时，请在各 D 脚本内改变开关默认值，避免把 D 专用环境变量传到 Prefill。原版主控可设 `SKIP_INITIAL_PROCESS_CLEANUP=1` 跳过按进程名清理，原版 P 脚本仍需自行检查共享内存清理行为。
- 希望从头跑普通压测时，用完整包解压到新目录，进入 `benchmarks/dyntra_lb/scripts` 执行。这个版本的入口不读取上一包的 config.sh、settings.py 或 serve_decoder.sh，也没有扩展版的 --check、--fixed 或 --profile 参数。不要将不同版本的主控与配置文件混用。

## 一次 LB 诊断

先在单机 16 张 Ascend 卡的部署环境中激活 CANN、vLLM、项目版 vLLM-Ascend、Mooncake，确认 python、python3 和 vllm 使用同一环境。Proxy 使用 fastapi、uvicorn 和 httpx。请根据实际环境设置 IP 和模型路径，使用已安装的插件时可省略源码目录。服务使用 --trust-remote-code，仅使用可信模型。

```bash
export HOST_IP=192.0.2.10
export MODEL_PATH=/path/to/Qwen3-30B-A3B-Instruct-2507
export VLLM_ROOT=/path/to/vllm
export ASCEND_ROOT=/path/to/vllm-ascend

VLLM_ASCEND_BALANCEROUTE=0 \
VLLM_ASCEND_KV_BLOCKS_ROUTING=0 \
VLLM_ASCEND_KV_BLOCKS_LOG=1 \
VLLM_ASCEND_KV_BLOCKS_STEP_LOG=1 \
bash automatic_benchmark.sh --modes lb --rounds 2 --num-prompts 100 -d dyntralb_quick_100.jsonl

grep -nE 'dyntra_lb_config|kv_blocks_route|kv_blocks_step|kv_pct=|modifications:|Out:|In:|DYNTRA_LB_PAUSE' log/decoder_lb.log | head -60
```

上例沿用原生请求分发，开启两个日志开关。短请求只验证流程，未必发生换入换出。要测短输入、长尾输出，可用 `FORCE_OUTPUT_LEN=1 bash automatic_benchmark.sh --modes bl,lb -n 3 -p 1000 -d rollout_tail.jsonl --disable-shuffle`。完整包附 100 条短样例及 1000 条合成长尾样例。每轮结果和各轮指标均值在 log/ 下对应模式的 TXT 末尾。各轮 P99 的均值与合并请求后重算的 P99 统计口径不同。同名服务日志在下次启动会覆盖。

## Decoder 里的开关

每个脚本都可独立运行。直接把形如 `${VLLM_ASCEND_KV_BLOCKS_STEP_LOG:-0}` 中的默认值改成 1，或从外部传值。已导出的环境变量优先。

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| VLLM_ASCEND_BALANCEROUTE | 0 | BR-0 分发。启用时下两项必须为 0 |
| VLLM_ASCEND_KV_BLOCKS_ROUTING | 0 | 按 KV 块负载分发，会改变选路 |
| VLLM_ASCEND_KV_BLOCKS_LOG | 0 | 请求分发时记录各 DP 的 KV 快照，可独立于 KV 路由开启 |
| VLLM_ASCEND_KV_BLOCKS_STEP_LOG | 0 | 逐 step 记录运行和等待队列的块数，以及 KV 池使用变化 |
| VLLM_ASCEND_DEVICE_UTIL_LOG | 1 | 随 step 记录启用设备利用率采样。只看 KV 可设为 0 |

前三个开关任一开启时加 --api-server-count 1。BalanceRoute 可配合逐步日志。只测 BalanceRoute 可用 `VLLM_ASCEND_BALANCEROUTE=1 VLLM_ASCEND_KV_BLOCKS_ROUTING=0 VLLM_ASCEND_KV_BLOCKS_LOG=0 bash automatic_benchmark.sh --modes bl -n 1 -p 100 -d dyntralb_quick_100.jsonl`。选 lb 则同时启用 DyntraLB。路由后端会检查 vLLM 源码版本，遇到 Unsupported vLLM 或 hash 不匹配应先核对实际加载的版本。

## 保留的原始差异

| 模式 | DyntraLB | enable_diagnostics | max-num-seqs | max-model-len | max-num-batched-tokens | 显存比例 |
| --- | --- | --- | --- | --- | --- | --- |
| bl | 关闭 | false | 64 | 36848 | 36848 | 0.9 |
| lb | static | true | 64 | 36848 | 36848 | 0.9 |
| dynam | dynamic | false | 8 | 110000 | 32768 | 0.8 |

只在 dynam 显式保留原来的 --async-scheduling，另外两种沿用框架默认。Prefill 使用 `PIECEWISE`，最大捕获尺寸为 1024。三种 Decode 模式均使用 `FULL_DECODE_ONLY`，最大捕获尺寸为 256。HCCL 缓冲区、前缀缓存及 Mooncake 配置保持各自原值。三组参数不同，直接比较时存在调度策略之外的影响因素。dynam 要观察计划请在其脚本把 enable_diagnostics 改为 true。默认新请求需超过 700 块才触发动态模式，P 端仍限制 36848 tokens，默认普通 P/D 流程中该门槛过高。试验可按输入长度调整 long_req_block_threshold，例如 32 块对应约 4096 tokens。仅输出长不能保证触发。

新版读取 `scheduler_config.dyntra_lb_config`。移除旧 ascend_scheduler_config，启用时显式写出该分支的暂停保护、2% 收益门槛及耗时参数。默认保留 max_pause_steps=4、min_run_steps=4。--recompute 和 --no-recompute 传入 scheduler_config.recompute_scheduler_enable。诊断使用 INFO。使用较早版本的 DyntraLBConfig 可能会报 Unknown dyntra_lb_config keys。

完整包保留主控启动顺序、原进度显示、脚本名、--modes 参数和原 P/D 卡号。保留之前的按模式均值、E2EL 和 STARTUP_TIMEOUT（默认每次等待 1200 秒）。移除了按进程名全局终止和共享内存清理，P 脚本隔离 D 的四个专用开关。P 启动脚本仍沿用原版 /usr/local/Ascend/cann/set_env.sh，非标准安装请调整该行。

已验证 Bash 语法、Python 编译、三种模式的实际命令参数和项目配置类、96 组开关，以及模拟服务三种模式各两轮的 TXT 均值。未在真实 NPU 服务器上跑模型、路由、通信或性能测试。
