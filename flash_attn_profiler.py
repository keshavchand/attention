import torch
import torch.nn.functional as F
import os

from flash_attn import triton_scaled_dot_product_attention

trace_dir = "./trace"
os.makedirs(trace_dir, exist_ok = True)
table_path = os.path.join(trace_dir, "table.txt")
trace_path = os.path.join(trace_dir, "trace.json")

def step(batch, head, token, head_dimention, dtype = torch.float32, device = "cuda", causal = True):
    q = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)
    k = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)
    v = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)
    with torch.profiler.record_function("triton_scaled_dot_product_attention"):
        return triton_scaled_dot_product_attention(q, k, v, is_causal = causal)

    with torch.profiler.record_function("F.scaled_dot_product_attention"):
        return F.scaled_dot_product_attention(q, k, v, is_causal = causal)

with torch.profiler.profile(
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        ) as prof:

    for _ in range(5):
        step(1, 5, 32, 256)
        prof.step()

prof.export_chrome_trace(trace_path)
prof.key_averages().table(sort_by="cuda_time_total", row_limit=15)
