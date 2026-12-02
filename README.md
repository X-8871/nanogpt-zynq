# nanoGPT-Zynq (QKT8 100 MHz PS+PL Co-Design)

基于 Xilinx Zynq-7000 (`XC7Z020`) 的 6 层字符级 Shakespeare `nanoGPT` PS+PL 协同推理工程，包含 Python W8A8 INT8/Q30 量化与位精确参考工具链、Vivado RTL 与 HLS IP 工程、Cortex-A9 裸机控制软件及串口上位机源码。

## 1. 项目目标与模型规格

- **目标**：实现字符级 `nanoGPT` 的 W8A8（INT8 权重与激活、INT32 累加、Q30 定点重量化）Zynq 端部署，并通过 PS+PL 协同与增量 KV Cache 完成低延时自回归字符生成。
- **模型配置**（Shakespeare character-level）：
  - `n_layer = 6`、`n_head = 6`、`n_embd = 384`（单头维度 `64`）
  - FFN 中间维度 `1536`、`block_size = 256`、`vocab_size = 65`、`bias = False`
  - 贪心解码（Greedy `argmax`），仅支持 65 字符词表内 ASCII 字符

## 2. 硬件平台与关键模块

- **目标器件**：Zynq-7000 `XC7Z020`（统一目标封装为 **`xc7z020clg400-2`**，对应 ALINX AX7020）
  - `vivado_project/nano_gpt.xpr` 与 `vivado_project/scripts/build_qkt8_100mhz_inprocess.tcl` 均已统一配置为 `xc7z020clg400-2`；
  - `artifacts/*.rpt` 与 `vivado_project/constraints/uart_sp2_v12_pl.xdc` 保留了早期同芯片同速级参考平台（`xc7z020clg484-2`，Smart Zynq SP2 V1.2）的签核基准报告与板级引脚约束以供溯源；在 `clg400-2`（AX7020）上启用 PL UART 桥时需按实际外接 USB-TTL 引脚更新 XDC 约束。
- **PL（100 MHz 时钟域）**：
  - 核心状态机与时分复用矩阵核：`vivado_project/rtl/hls_kernel_chain_axis_full_only_core_ffn64_qp16_pipe100_qkt8.v`
    - Q/K/V 与 Output Projection 16 路并行（`QKV16`）
    - Attention QK 转置 8 路点积（`QKT8`）
    - FFN 64 路并行（`FFN64`）
    - DDR 增量 K/V Cache（`ROW_START = active_rows - 1`）
    - 片上 LM Head ROM：`vivado_project/rtl/lm_head_rom_const.svh`
  - HLS 算子源码与封装：`hls/source/`（`layernorm_kernel`、`gelu_embed_kernel`、`tiled_matmul`、`mha_kernel`）及对应的 Verilog 封装（`vivado_project/rtl/*_hls_wrapper.v`）
  - PL 串口桥：`vivado_project/rtl/pl_uart_ps_bridge.v`（115200 baud, 8N1）
  - Block Design：`vivado_project/nano_gpt.srcs/sources_1/bd/system/system.bd`（Zynq7 PS、AXI DMA、SmartConnect、PL 加速核）

### 手写 RTL 与 HLS 算子模块边界

| 模块 / 文件 | 实现方式 | 职责说明 |
|---|---|---|
| `hls_kernel_chain_axis_full_only_core_ffn64_qp16_pipe100_qkt8.v` | 手写 / 定点化改造 RTL | 全模型核心控制 FSM、QKV16 / QKT8 / FFN64 时分复用乘加核、DDR 增量 KV Cache 访存与 Q30 重量化流水线 |
| `hls_kernel_chain_axis_top.v`、`hls_kernel_chain_axis_wrapper.v` | 手写 RTL | AXI-Lite 寄存器译码、AXI4-Master 读写调度与顶层信号互联 |
| `pl_uart_ps_bridge.v` | 手写 RTL | 115200 baud 8N1 串口收发状态机与 AXI-Lite 状态/数据寄存器桥 |
| `lm_head_rom_const.svh` | 脚本生成 SV 常量头文件 | LM Head 权重片上 ROM 映射 |
| `hls/source/{layernorm,gelu_embed,tiled_matmul,mha}_kernel` | Vitis HLS C++ IP | 早期算子原型与独立子核，生成 RTL 位于 `hls/generated/` 并通过 `*_hls_wrapper.v` 接入工程供参考/对比 |
- **PS（ARM Cortex-A9 裸机）**：
  - `ps/src/main.c`、`startup.S`、`lscript.ld`：字符级编解码、DDR 参数与 Cache 调度、AXI-Lite 控制寄存器配置、状态轮询与串口控制台交互。
- **Python 量化与参考工具**：
  - `python/nanoGPT/`：原始 nanoGPT 训练/采样代码及 `tools/` 下 32 个定点仿真、量化评估、硬件参数与 DDR 镜像打包脚本。
  - `01_VSCode_Python/`：快速量化与 FP32 vs Q30 INT8 token 对比入口。
- **上位机工具**：
  - `host_tools/nanogpt_uart_gui/`：基于串口通信的 Python GUI 源码与 PyInstaller 打包配置。

## 3. 目录结构

```text
.
├── 01_VSCode_Python/          # W8A8 量化演示与 FP32/Q30 token 控制台入口
├── artifacts/                 # 路由后时序/资源报告与签核摘要 (VALIDATION.md)
├── hls/
│   ├── source/                # HLS C++ 算子源码与 C Testbench
│   └── generated/             # Vivado XPR 直接引用的 HLS 生成 Verilog 与 LUT
├── host_tools/
│   └── nanogpt_uart_gui/      # 串口上位机源码 (app.py / protocol.py / serial_worker.py)
├── ps/
│   ├── src/                   # Cortex-A9 裸机源码 (main.c / startup.S / lscript.ld)
│   └── scripts/               # 裸机编译、JTAG 调试与内存/阶段转储脚本
├── python/
│   ├── nanoGPT/               # nanoGPT 模型、配置、数据集准备与 tools/ 定点导出工具
│   └── fpga/                  # 量化形状与头文件元数据
├── reference/                 # RTL $readmemh LUT/乘数表 (.mem)、PS 参数头及 Q30 摘要
├── validation/                # 200-token 板级实测日志、3 轮性能 profile 与下载脚本
├── vitis/                     # Vitis Classic 工作区构建脚本与验证记录
├── vivado_project/            # Vivado 工程 (.xpr)、Block Design、RTL、约束、IP 与脚本
├── NanoGPT_PS+PL_重要参数汇总.md
└── PERFORMANCE_RESOURCES.md
```

## 4. 已验证的实测指标（QKT8 100 MHz 签核版本）

以下结果记录于 `PERFORMANCE_RESOURCES.md`、`artifacts/VALIDATION.md` 与 `validation/qkt8_everything_*.log`：

- **PL 时序**（100.000 MHz，0.750 ns setup uncertainty）：WNS `+0.181 ns`、TNS `0.000 ns`、WHS `+0.036 ns`。
- **路由后资源**（`XC7Z020`）：LUT `27,630 / 53,200 (51.94%)`、FF `31,892 / 106,400 (29.97%)`、BRAM `109 / 140 (77.86%)`、DSP `114 / 220 (51.82%)`。
- **功能一致性**：
  - ModelSim 第 0–5 层 Q/K/V/Attention/Projection：`mismatch = 0`；
  - 板级 6 层 hidden：`mismatch = 0 / 4224` bytes；
  - 板端与 Python Q30 200-token 生成序列：`mismatch = 0 / 200`（`validation/qkt8_everything_200.log`）。
- **推理延时**：3 轮板级平均 `43,151,071` ticks（ARM Global Timer 333.333333 MHz）= `129.453 ms/token`（约 `7.72 char/s`，其中 FFN 占 `48.74%`）。
- **INT8/Q30 质量**（硬件对齐 `S256 / D384 / L6`）：FP32 PPL `4.333494` → INT8/Q30 PPL `4.509458`（回退 `4.0606%`）。

## 5. 复现与仿真说明

> 注意：仓库未纳入大体积二进制文件（FP32 `ckpt.pt`、INT8 `int8_state_dict.pt`、`weights.bin`、`.bit`/`.dcp`/`.xsa`/`.elf`/`.exe`），复现前需按需重新训练/导出或本地综合编译。

1. **数据集准备与 FP32 训练**（参考 `python/nanoGPT/README.md`）：
   ```bash
   python python/nanoGPT/data/shakespeare_char/prepare.py
   python python/nanoGPT/train.py python/nanoGPT/config/train_shakespeare_char.py
   ```
2. **INT8 量化与硬件参数导出**：
   - 使用 `python/nanoGPT/tools/eval_int8_reference.py`、`export_bittrue_hardware_params.py`、`pack_int8_full_ddr_image.py` 等脚本生成 `int8_state_dict.pt` 与 DDR 镜像。
   - 快速量化与对比入口位于 `01_VSCode_Python/01_quantize_int8.py` 与 `02_token_console.py`（依赖本地生成的 `ckpt.pt` 及 `int8_state_dict.pt`）。
3. **Vivado PL 仿真与综合实现**：
   - 仿真脚本：`vivado_project/scripts/run_full_model_multilayer_real_hls_sim.ps1`（需本地配置 ModelSim 路径）。
   - 综合与实现：在仓库根目录以 Vivado Batch 模式运行 `vivado_project/scripts/build_qkt8_100mhz_inprocess.tcl`（或打开 `vivado_project/nano_gpt.xpr`）。该脚本在根目录执行以确保 RTL 中 `$readmemh("reference/int8_alignment/hardware_params/...")` 路径正确解析。
4. **PS 裸机编译与串口上位机**：
   - 裸机编译脚本：`ps/scripts/build.ps1` 与 `vitis/create_or_refresh_workspace.ps1`（使用前需将脚本中的本地 Vivado/Vitis 安装路径调整为本机路径，并将 `vitis/create_or_refresh_workspace.ps1` 中的历史工程路径更新为 `vivado_project/nano_gpt.xpr`）。
   - 上位机源码运行：`python host_tools/nanogpt_uart_gui/app.py`。

## 6. 已知限制与说明

- `hls/README.md` 记录了 Vitis Unified IDE 2025.2 在 Windows 下执行 HLS C 仿真时存在启动器（`loader` vs `loader.bat`）调用问题，当前 HLS Verilog 产物已直接保留在 `hls/generated/` 供 Vivado 引用。
- `ps/src/main.c` 默认通过 PL UART 桥（`0x40000074`–`0x4000007C`）收发串口；在 ALINX AX7020（`xc7z020clg400-2`）上使用时，需在约束文件中将 `uart_rx` / `uart_tx` 绑定到外接 USB-TTL 对应的 PL 扩展 IO（若改用板载 PS MIO UART1，则需在 PS 侧自行初始化并切换至 PS UART1 控制器）。
- 仓库部分 `.ps1`/`.tcl`/`.cmd` 脚本保留了原开发机工具安装路径（如 `F:\Vivado2025.2`、`D:\modelsim2020.4`），跨机使用前需按本机环境修改。
