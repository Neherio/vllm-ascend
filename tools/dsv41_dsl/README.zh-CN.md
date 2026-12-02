# DSV4.1 Decode 的 CANNBotDSL 预编译算子

A5 的 Ubuntu 和 openEuler Dockerfile 会在构建镜像时把两个算子编进同一个 `dsv41-dsl-kernels` wheel，再用 pip 安装到镜像。服务开机可以直接使用该 wheel。预编译操作使用 CANN SDK，构建时无需分配 NPU。

| 入口 | 推理时执行的工作 | 使用条件 |
| --- | --- | --- |
| `prolog_q_rope` | 为 BF16 Q 的 512 维里最后 64 维做交错 RoPE，适配层并行处理 Q 和 SWA KV 写入 | 纯 Decode，原生支持的 packed SWA writer，64 个本地 Q 头，Q LoRA rank 1280 |
| `epilogue_rope_quant` | 对 BF16 attention context 的最后 64 维做逆 RoPE，生成 MXFP8 E4M3 激活，并将相邻 E8M0 字节按 DeepGEMM Wo 需要的物理顺序直接写出 | 纯 Decode，FP8 Wo 投影已启用，TP1、64 个本地头、head dim 512，输入未补行 |

每个算子随包发布 M96、M128、M192、M256 四个静态版本。M 是卡上的 query token 数，包括投机验证的 token。单请求长度、系统总并发和 M 是不同量。两组部署中观测到主模型与草稿分别使用 128/96 和 256/192。Prefill（包括 M4096）、混批、非连续 RoPE 表、未覆盖的 M 继续走已有实现。纯 Decode 时两条入口也分别判断各自的资格。

### 从源码构建、安装

在与推理环境相同的主机架构和 CANN SDK 中执行以下命令。该构建器读取当前仓库中的两个 DSL 源文件及附带许可证。已验证的组合是 AArch64、Ascend 950 `dav-3510`、CANNBotDSL 0.8.4。

镜像装有两个名字相近的 Python 发行包。CANN SDK 带的 `cannbot-dsl==0.8.4` 提供 `import cannbotdsl`，两条 AOT 入口使用它。Ascend 镜像源上的 `cannbotdsl==0.8.2` 提供 `import cannbot_dsl`，已有 `cannbot-arena-net-ops==0.3.0` 固定依赖这个版本。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /vllm-workspace/vllm-ascend
wheelhouse="$(mktemp -d)"
python3 tools/dsv41_dsl/build_wheel.py --output "$wheelhouse"
python3 -m pip install --no-deps --no-index "$wheelhouse"/dsv41_dsl_kernels-*.whl
```

同一环境中的其他节点只须安装构建出的 wheel，或直接加载已经装好 wheel 的镜像。正式 A5 镜像内保留一份安装包在 `/opt/vllm-ascend/wheels/`。服务无需设置编译标志和 `PYTHONPATH`。若单独升级 wheel，请同时部署含这两个 attention 入口的 vLLM Ascend 版本。

### 在分配到 NPU 的容器中检查

```bash
python3 - <<'PY'
import torch, torch_npu
from dsv41_dsl_kernels import load
torch.npu.set_device(0)
for op in ("prolog_q_rope", "epilogue_rope_quant"):
    for m in (96, 128, 192, 256):
        assert load(op, m) is not None, (op, m)
    assert load(op, 127) is None
PY
```

Wheel 中每个变体含一个 ELF 和 CANNBotDSL 保存的元数据。服务通过 `cannbotdsl.load` 直接加载 ELF，进程内复用同一个 provider。SDK 版本、NPU 架构或 M 不匹配时，调用方继续走原计算路径；缺文件或损坏的 ELF 会显式报错。DeepGEMM 自身的 Wo 编译缓存独立管理。Wo 按每 16 行一档的模板处理 M≤256，适配层在合格权重加载时预热，首次准备时间应与 DSL wheel 的加载耗时分别看。

### 数据布局与验证边界

Epilogue 的 FP8 激活是连续 `[M,8,4096]`；两个 E8M0 字节打成一项 int16，逻辑视图 `[M,8,64]` 的 stride 为 `(1,64*M,M)`。底层以连续 `[512,M]` 写，后续视图和 DeepGEMM Wo 共享这块存储。RoPE 表为连续 FP32，每个 token 64 项，两两相邻位置使用同一角。Wo 权重沿用模型加载时准备的格式。Attention、KV 页格式与 PD 传输协议沿用现有接口。

验证时使用非零正弦和余弦，并逐字节对比 E4M3 激活、E8M0 scale，以及真实 WoA/WoB 权重计算的 BF16 输出。在两个独立进程中禁用 DSL 编译入口、捕获并回放 NPU 图，可以同时核实精度和服务首次执行无需编译。算子计时应覆盖从逆 RoPE 到最终 Wo 输出的同一窗口，整网收益还取决于实际命中层数和各层的 M。
