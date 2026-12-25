# 离线构建 CATLASS 依赖

在源码根目录执行安装。构建脚本会校验随附归档的 SHA256 并自动解压。请保留根目录下的 `.gitmodules`、`catlass-41bf90da-headers.tar.gz` 和同名的 `.sha256` 文件。

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

## 版本和范围

- [CATLASS](https://gitcode.com/cann/catlass.git) 固定在 `41bf90da655bba3c66d0acd7e00abe33960ecfd6`，归档包含构建所需的头文件及许可文件。
- [构建依赖目录](csrc/cmake/third_party/archives/README.md) 包含 makeself、JSON、Abseil 和 Protobuf 的源码归档。请保留其中的 `SHA256SUMS`。如果校验失败，请核对归档是否完整。
- 解压的工程可在无 Git 历史的环境中构建。打包时版本号回退到 `0.0.0`。
- CANN、编译器、PyTorch、torch-npu 和已编译的算子需要在目标环境准备或构建。离线依赖测试范围见[验证记录](DYNTRALB_VALIDATION.md)。
