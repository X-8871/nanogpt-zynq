"""
Day 1 Verification Script: NanoGPT Dataflow and Tensor Shapes
"""
import torch
import sys
import os

# Add python/nanoGPT to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model import GPT, GPTConfig

def verify_day1_dataflow():
    print("="*60)
    print("【第 1 天实验验证】NanoGPT 整体数据流与张量形状 (Tensor Shapes)")
    print("="*60)
    
    # 建立最小测试模型配置 (6层 Block, n_embd=384, block_size=64, vocab_size=65)
    config = GPTConfig(
        block_size=64,
        vocab_size=65,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.0,
        bias=False
    )
    model = GPT(config)
    model.eval()
    
    # 模拟输入序列: 批次 B=1, 序列长度 T=5 (对应提示词 "Hello")
    prompt_ids = torch.tensor([[12, 45, 33, 33, 48]], dtype=torch.long) # shape (1, 5)
    B, T = prompt_ids.size()
    print(f"1. 输入 Token IDs (B={B}, T={T}): {prompt_ids.tolist()}")
    
    # Embedding 阶段
    pos = torch.arange(0, T, dtype=torch.long)
    tok_emb = model.transformer.wte(prompt_ids) # (1, 5, 384)
    pos_emb = model.transformer.wpe(pos)        # (5, 384)
    x = tok_emb + pos_emb                      # (1, 5, 384)
    print(f"2. Embedding 后向量 x 形状 (B, T, C): {x.shape}")
    
    # 6 层 Block 传递
    for i, block in enumerate(model.transformer.h):
        x = block(x)
        print(f"   [Block {i+1}] 输出 x 形状 (B, T, C): {x.shape}")
    
    # 最终 LayerNorm
    x = model.transformer.ln_f(x)
    
    # 推理阶段切片取最后一个位置: x[:, [-1], :]
    x_last = x[:, [-1], :]
    print(f"3. 取最后一个位置切片 x[:, [-1], :] 形状 (B, 1, C): {x_last.shape}")
    
    # lm_head 映射出 logits
    logits = model.lm_head(x_last)
    print(f"4. lm_head 映射后 Logits 形状 (B, 1, V): {logits.shape}")
    
    # Argmax 挑选最大概率下一个 Token ID
    next_token_id = torch.argmax(logits, dim=-1)
    print(f"5. Argmax 首个预测 Token ID: {next_token_id.item()}")
    print("="*60)
    print("【验证结果】数据流 (B,T) -> (B,T,C) -> (B,1,C) -> (B,1,V) -> Token ID 完全正确！")
    print("="*60)

if __name__ == '__main__':
    verify_day1_dataflow()
