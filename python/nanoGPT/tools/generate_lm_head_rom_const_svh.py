"""将 LM Head 的十六进制参数生成可综合的 SystemVerilog 常量函数。"""

from pathlib import Path


def read_hex_words(path: Path, width: int) -> list[int]:
    """读取每行一个十六进制字，并检查其位宽。"""
    words: list[int] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = raw_line.strip()
        if not text:
            continue
        value = int(text, 16)
        if value < 0 or value >= (1 << width):
            raise ValueError(f"{path}:{line_number} 超出 {width} 位范围: {text}")
        words.append(value)
    return words


def generate_header(weights: list[int], scales: list[int]) -> str:
    """生成不依赖 readmemh 路径的 LM Head 权重和 scale 查找函数。"""
    lines = [
        "// 此文件由 generate_lm_head_rom_const_svh.py 自动生成，请勿手工修改。",
        "// 这些常量用于避免 Vivado 综合时因工作目录不同而丢失 ROM 初始化数据。",
        "",
        "function automatic logic [63:0] lm_head_weight_const(input logic [11:0] addr);",
        "    begin",
        "        case (addr)",
    ]
    for index, value in enumerate(weights):
        lines.append(f"            12'd{index}: lm_head_weight_const = 64'h{value:016X};")
    lines.extend(
        [
            "            default: lm_head_weight_const = 64'd0;",
            "        endcase",
            "    end",
            "endfunction",
            "",
            "function automatic logic [31:0] lm_head_scale_const(input logic [6:0] addr);",
            "    begin",
            "        case (addr)",
        ]
    )
    for index, value in enumerate(scales):
        lines.append(f"            7'd{index}: lm_head_scale_const = 32'h{value:08X};")
    lines.extend(
        [
            "            default: lm_head_scale_const = 32'd0;",
            "        endcase",
            "    end",
            "endfunction",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """从项目根目录生成 RTL 使用的 LM Head 常量头文件。"""
    project_root = Path(__file__).resolve().parents[3]
    params = project_root / "reference" / "int8_alignment" / "hardware_params"
    weights = read_hex_words(params / "lm_head_weights_padded64.mem", 64)
    scales = read_hex_words(params / "lm_head_scale_ratio_q30.mem", 32)
    if len(weights) != 3456:
        raise ValueError(f"LM Head 权重数量应为 3456，实际为 {len(weights)}")
    if len(scales) != 65:
        raise ValueError(f"LM Head scale 数量应为 65，实际为 {len(scales)}")
    output = project_root / "vivado_project" / "rtl" / "lm_head_rom_const.svh"
    output.write_text(generate_header(weights, scales), encoding="utf-8", newline="\n")
    print(f"已生成 {output}")
    print(f"权重数量={len(weights)} scale数量={len(scales)}")


if __name__ == "__main__":
    main()
