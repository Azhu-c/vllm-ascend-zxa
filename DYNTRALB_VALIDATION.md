# DyntraLB 验证记录

## 本地检查

验证平台为 macOS arm64，Python 3.12、PyTorch 2.10.0 CPU、pytest 8.4.2。目标服务器记录的 Python 版本为 3.11.10。独立测试加载工程中的 Python 代码，通过替身模拟 vLLM 调度环境，集合通信使用真实的本机 Gloo 进程组。

| 范围 | 结果 |
| --- | --- |
| DyntraLB 独立测试 | 283 项通过。覆盖规划、暂停与恢复、在途输出、KV 预取与容量、路由、取消请求和可选 CP 兼容性 |
| 无 CP 多进程通信 | 计入上行。3 个 rank 包含空闲 rank，测试同长度请求的身份映射、暂停保护和两次 AllGather |
| 离线构建依赖 | 21 项通过，覆盖 CATLASS、CMake 依赖和归档校验 |
| 与上传代码对照 | 随机种子 24735，关闭 CP，2 至 8 个 rank。2,000 组规划结果一致，10,045 个 LB1 消息与原始编码逐字节一致，包括带和不带 KV 预算的情况 |
| 打包 | 在无 Git 元数据的副本上成功构建 Python wheel，关闭自定义算子编译 |

随机对照只比较规划器输出和通信编码，未比较真实模型生成结果。可选 CP 的兼容测试在各自用例内显式开启，示例配置仍关闭 CP。

## 复跑独立测试

在工程根目录运行。需要 NumPy、带 Gloo 的 PyTorch、pytest、CMake、Git 及常用构建工具。回环通信受限时，请在能绑定本机端口的环境运行多进程用例。

```bash
python -m pytest -q --confcutdir=tests/standalone tests/standalone
```

如只复测无 CP 的调度路径，可只运行 `tests/standalone/dyntra_lb` 并添加 `--ignore=tests/standalone/dyntra_lb/test_dynamic_cp.py`。

## 在昇腾环境继续验证

本地环境没有 CANN、NPU、torch-npu 和完整 vLLM 运行时。尚未运行 Ascend 原生算子编译、依赖该运行时的单元测试、HCCL、模型推理和 P/D 端到端压测。暂时无法据此判断吞吐或 TPOT 改善幅度。

1. 按[安装与配置说明](README_DYNTRALB.md)构建插件。确认加载路径及 vLLM 版本，先以原生调度和路由验证现有 P/D 服务。
2. 在 Decode 侧应用无 CP 示例，短时设置 `enable_diagnostics=true`，检查日志中 `dynamic_cp_config.enabled = False`、工作负载快照及计划，确认所有 rank 能从空闲恢复。
3. 混合长短请求，覆盖远端 KV 未就绪、内存紧张、取消、暂停及恢复。核对请求完成数、输出和错误日志。按需要单独启用 KV 路由，复测显式指定 rank 和并发请求。
4. 关闭诊断日志，用相同的模型、输入、采样参数、并发和拓扑做对照。分别记录吞吐、长短请求 TPOT 及尾延迟、KV 峰值和抢占次数。
