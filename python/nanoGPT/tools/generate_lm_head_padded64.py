from __future__ import annotations

import argparse
from pathlib import Path


D_MODEL = 384
VOCAB_SIZE = 65
LM_HEAD_OFFSET = 0x00A20000
PADDED_VOCAB_SIZE = 72


def generate(weights_path: Path, output_path: Path) -> None:
    """从当前 DDR 权重镜像生成 RTL 使用的 64-bit LM Head ROM。"""
    weights = weights_path.read_bytes()
    lm_head_size = D_MODEL * VOCAB_SIZE
    end = LM_HEAD_OFFSET + lm_head_size
    if len(weights) < end:
        raise ValueError(f"权重文件长度不足：需要至少 {end} 字节，实际为 {len(weights)} 字节")

    lm_head = weights[LM_HEAD_OFFSET:end]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="ascii", newline="\n") as output:
        for dim in range(D_MODEL):
            row = lm_head[dim * VOCAB_SIZE : (dim + 1) * VOCAB_SIZE]
            for group_start in range(0, PADDED_VOCAB_SIZE, 8):
                word = 0
                for lane in range(8):
                    token = group_start + lane
                    value = row[token] if token < VOCAB_SIZE else 0
                    word |= value << (lane * 8)
                output.write(f"{word:016X}\n")


def parse_args() -> argparse.Namespace:
    """解析权重输入和 ROM 输出路径。"""
    parser = argparse.ArgumentParser(description="生成 384x65 LM Head 的 64-bit RTL ROM 文件")
    parser.add_argument("--weights", type=Path, required=True, help="当前 DDR 权重镜像 weights.bin")
    parser.add_argument("--output", type=Path, required=True, help="RTL 使用的 lm_head_weights_padded64.mem")
    return parser.parse_args()


def main() -> None:
    """执行 LM Head ROM 生成。"""
    args = parse_args()
    generate(args.weights, args.output)


if __name__ == "__main__":
    main()
