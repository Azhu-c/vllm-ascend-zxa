# vLLM Ascend · DyntraLB（关闭动态 CP）

本目录包含完整的 vLLM Ascend 插件工程，可以单独解压、构建和安装。基础代码来自 [Azhu-c/zxavllm 的 dyntralb-tpot--kv 分支](https://github.com/Azhu-c/zxavllm/tree/dyntralb-tpot--kv)，固定在 [adfb87b](https://github.com/Azhu-c/zxavllm/commit/adfb87b90f37be61402cc99226a7e944888a3463)。调度、路由和 worker 侧改动以服务器上传的 17 个源码文件及 3 个测试文件为依据。其余模块沿用该提交。平台入口引用的可选 BalanceRoute 模块在上传包及分支中均缺失，采用项目已有的 BR-0 实现补齐，默认关闭。

## 安装

上传包记录的环境为 Python 3.11.10、vLLM `0.26.1rc1.dev183+g0351e9aa1.empty`、vllm-ascend `0.0.0`。建议先在同版本的独立昇腾环境验证。保留原来的 vLLM、CANN、PyTorch、torch-npu、编译工具链和 SOC_VERSION。源码包内附 CATLASS 头文件归档和构建依赖，详见[离线构建说明](INSTALL_CATLASS_OFFLINE.md)。

在空目录解压，在目标 Python 环境执行以下命令。安装会更新该环境使用的 vLLM Ascend 插件。

```bash
tar -xzf vllm-ascend-dyntralb.tar.gz
cd vllm-ascend
python -m pip install -e . --no-deps --no-build-isolation
python -c 'import importlib.metadata as m, vllm_ascend as a; print(m.version("vllm"), a.__file__)'
```

## 启用无 CP 的 Decode 调度

适用于 P/D 分离，Decode 为单机内部 DP，DP 数量大于 1，原有 KV 传输配置的 `kv_role` 为 `kv_consumer`。只在 Decode 侧启用。避免同时设置 `enable_balance_scheduling` 或 `profiling_chunk_config.enabled`。要完全关闭上下文并行，请保持固定 DCP 和 PCP 的并行度均为 1。

将[示例配置](examples/dyntra_lb/decode-no-cp.json)作为现有 Decode 启动命令的参数片段，工作目录为工程根目录。

```bash
--additional-config "$(cat examples/dyntra_lb/decode-no-cp.json)"
```

已有 `--additional-config` 时，将示例中的字段合并到原有的 `scheduler_config` 下，保留其他业务设置，命令中只传一次该参数。保留原有模型、TP、DP、MTP 和 KV 连接器参数。所有 Decode rank 应使用同一份代码和配置，一起重启。

| 功能 | 直接安装后的行为 | 示例行为 |
| --- | --- | --- |
| DyntraLB | 默认关闭 | 开启，`static` 从第 0 步开始，每步评估 |
| 动态 CP | 默认关闭 | `dynamic_cp_config.enabled=false`，不借用空闲 rank 做注意力计算 |
| 重计算调度 | 默认关闭 | 显式关闭 |
| 本地 KV 准入保护 | 在 DyntraLB 调度器内默认开启 | 占用比例上限 0.95，预留 128 个增长 token 参与估算 |
| 请求入口路由 | 采用 vLLM 原有路由 | 保持原有路由，按需单独打开 KV 路由 |

上传包没有完整启动命令。示例选择静态模式以便短请求测试也能触发调度。需要按长请求触发时改用 `mode="dynamic"`，按负载设置 `start_step`、`long_req_block_threshold` 和 `dynamic_max_step`。这个模式开关只控制负载均衡的触发时机。

## 可选的 KV 感知路由

如需新请求按各 rank 已有的逻辑 KV 块负载分流，在 Decode 启动前设置以下环境变量，并给服务传入 `--api-server-count 1`。保持内部 DP，关闭 external 和 hybrid LB。

```bash
export VLLM_ASCEND_KV_BLOCKS_ROUTING=1
export VLLM_ASCEND_KV_BLOCKS_LOG=0
export VLLM_ASCEND_KV_BLOCKS_STEP_LOG=0
export VLLM_ASCEND_BALANCEROUTE=0
```

开启 KV 路由后，每个请求分发前都会收集各 rank 的运行和等待队列快照，优先选择逻辑 KV 块总数最少的 rank。负载相同时轮转，显式指定 rank 时遵循指定值。关闭路由时将 `VLLM_ASCEND_KV_BLOCKS_ROUTING` 置为 0。日志开关独立生效。路由扩展校验 vLLM 的引擎和客户端源码，支持本项目登记的 `0351e9aa1`、`58d3918` 和 `568afb3` 源文件。若出现校验错误，先核对实际加载的 vLLM 路径和本地修改。

## 调度时的 KV 余量

可在所有 Decode rank 的 `scheduler_config` 下加入 `"kv_blocks_headroom": {"reserve_fraction": 0.05, "growth_tokens": 16}`。省略时关闭这项额外保护，空对象使用上述默认值。原有的 `dyntra_lb_kv_guard` 独立生效。

DyntraLB 在预取、请求准入和换入换出时预留物理 KV 块，并在暂停运行请求前复查换入预算。入口路由只看逻辑负载，不读取这项配置，也不订阅余量报告。旧配置的 `report_interval_ms` 仍可保留，已无调度或路由效果。

## 代码和验证

- [调度器](vllm_ascend/core/dyntra_lb_scheduler.py)先预取远端 KV，再筛选可准入请求。执行计划前复查请求身份、状态及容量。暂停的本地请求保留 KV，仍在途的输出返回后才允许恢复。
- [规划器](vllm_ascend/core/dyntra_lb_planner.py)比较保持、交换和仅暂停三种动作。仅暂停会暂缓本步运行，请求仍可恢复。跨 rank 共享负载信息，请求和 KV 保留在所属 rank。
- [引擎接入](vllm_ascend/patch/platform/patch_dyntra_lb_core.py)和 [LB1 编码](vllm_ascend/core/dyntra_lb_wire.py)用两次 AllGather 交换长度和内容。空闲 rank 也参与，计划按本地槽位映射回请求 ID。
- [本地 KV 保护](vllm_ascend/core/dyntra_lb_kv_guard.py)检查实际分配预算。[入口路由](vllm_ascend/patch/platform/patch_kv_blocks_routing.py)处理新请求的 rank 选择。这两个功能可分别配置。

详见[测试记录与上机检查](DYNTRALB_VALIDATION.md)和[参数说明](docs/source/user_guide/feature_guide/dyntra_lb.md)。
