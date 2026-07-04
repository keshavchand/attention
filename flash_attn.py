import os
# os.environ['TRITON_INTERPRET'] = '1'
os.environ['TRITON_PRINT_AUTOTUNING'] = '1'

import triton
import triton.language as tl
import torch
import torch.nn.functional as F
from math import sqrt

TORCH_TO_TRITON_DTYPE_CONVERSION = {
        torch.float32: tl.float32,
        torch.float16: tl.float16,
}

@triton.heuristics(values={
    'BlockSizeH': lambda args: triton.next_power_of_2(args['dh']),
    'scale': lambda args: 1 / sqrt(args['dh']),
    'accumulator_dtype': lambda args: tl.float32,
    'result_dtype': lambda args: TORCH_TO_TRITON_DTYPE_CONVERSION[args['q_ptr'].dtype],
})
@triton.autotune(configs=[
            triton.Config(
                kwargs={
                    'BlockSizeQO': 2 ** i,
                    'BlockSizeKV': 2 ** j,
                }, num_warps=4
            ) 
            for i in [2, 3]
            for j in [4]
        ],
        key = ["dh"]
)
@triton.jit
def triton_scaled_dot_product_attention_impl(
            q_ptr, k_ptr, v_ptr, out_ptr,
            q_batch_stride, q_head_stride, q_token_stride, q_element_stride,
            k_batch_stride, k_head_stride, k_token_stride, k_element_stride,
            v_batch_stride, v_head_stride, v_token_stride, v_element_stride,
            out_batch_stride, out_head_stride, out_token_stride, out_element_stride,
            B: tl.constexpr, 
            h: tl.constexpr, 
            t: tl.constexpr, 
            dh: tl.constexpr, 
            scale: tl.constexpr,
            BlockSizeH: tl.constexpr,
            BlockSizeQO: tl.constexpr, 
            BlockSizeKV: tl.constexpr,

            accumulator_dtype: tl.constexpr,
            result_dtype: tl.constexpr,
    ):
        
    token_block = tl.program_id(0)
    batch_head_block = tl.program_id(1)
    batch_id = batch_head_block // h
    head_id = batch_head_block % h

    q = tl.make_tensor_descriptor(
            q_ptr + q_batch_stride * batch_id + q_head_stride * head_id,
            shape = [t, dh],
            strides = [q_token_stride, q_element_stride],
            block_shape = [BlockSizeQO, BlockSizeH],
    );

    k = tl.make_tensor_descriptor(
            k_ptr + k_batch_stride * batch_id + k_head_stride * head_id,
            shape = [t, dh],
            strides = [k_token_stride, k_element_stride],
            block_shape = [BlockSizeKV, BlockSizeH],
    );

    v = tl.make_tensor_descriptor(
            v_ptr + v_batch_stride * batch_id + v_head_stride * head_id,
            shape = [t, dh],
            strides = [v_token_stride, v_element_stride],
            block_shape = [BlockSizeKV, BlockSizeH],
    );

    o = tl.make_tensor_descriptor(
            out_ptr + out_batch_stride * batch_id + out_head_stride * head_id,
            shape = [t, dh],
            strides = [out_token_stride, out_element_stride],
            block_shape = [BlockSizeQO, BlockSizeH],
    );
    
    query_token = token_block * BlockSizeQO
    query = q.load([query_token, 0])
    query_tokens = query_token + tl.arange(0, BlockSizeQO)

    out = tl.zeros([BlockSizeQO, BlockSizeH], dtype = accumulator_dtype)
    global_max = tl.full([BlockSizeQO, 1], -float("inf"), dtype = accumulator_dtype)
    denominator = tl.zeros([BlockSizeQO, 1], dtype = accumulator_dtype)

    iter_count = tl.cdiv(query_token + BlockSizeQO, BlockSizeKV)
    for i in range(iter_count):
        kv_token = i * BlockSizeKV
        key = tl.trans(k.load([kv_token, 0]))
        value = v.load([kv_token, 0]).cast(accumulator_dtype)

        
        kv_tokens = kv_token + tl.arange(0, BlockSizeKV)
        causal_mask = query_tokens[:, None] >= kv_tokens[None, :]

        # query += tl.zeros([BlockSizeQO, BlockSizeH], dtype=tl.float32) # @Debug
        # key += tl.zeros([BlockSizeH, BlockSizeKV], dtype=tl.float32) # @Debug
        # value += tl.zeros([BlockSizeKV, BlockSizeH], dtype=tl.float32) # @Debug

        x = tl.dot(query, key, input_precision = "ieee")
        x *= scale
        x = tl.where(causal_mask, x, -float("inf"))
        local_max = tl.max(x, axis = 1, keep_dims = True)
        local_max = tl.maximum(local_max, global_max)
        x -= local_max 

        # Correction factor
        correction_factor = tl.exp(global_max - local_max)
        out *= correction_factor
        denominator *= correction_factor
        global_max = local_max

        numerator = tl.exp(x)
        # numerator += tl.zeros([BlockSizeQO, BlockSizeKV], dtype=tl.float32) # @Debug
        denominator += tl.sum(numerator, axis = 1, keep_dims = True)

        out = tl.dot(numerator, value, acc = out, input_precision = "ieee")

    out = out / denominator
    if accumulator_dtype != result_dtype:
        o.store([query_token, 0], out.cast(dtype=result_dtype, fp_downcast_rounding="rtne"))
    else:
        o.store([query_token, 0], out)



def triton_scaled_dot_product_attention(q, k, v, is_causal = True):
    assert is_causal == True, "Currently support only causal"
    assert q.shape[-1] == k.shape[-1] 
    assert k.shape[-1] == v.shape[-1] 

    b, h, t, dh = q.shape
    out = torch.empty_like(q)
    grid = lambda x: (triton.cdiv(t, x["BlockSizeQO"]), b * h)

    triton_scaled_dot_product_attention_impl[grid](
            q, k, v, out,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            b, h, t, dh,
    )
    return out

@triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names = ["token_count"],
            x_vals = [2 ** i for i in range(1, 15)],
            line_arg='provider',  # Argument name for different lines
            line_vals=['torch', 'triton'],  # Label keys
            line_names=['Torch', 'Triton'],  # Display names
            plot_name='flash-attn-performance',  # Plot file name
            ylabel='GB/s',  # Metric unit
            args = {
                "head_dim": 256,
            },
        )
)
def benchmark(token_count, head_dim, provider):
    batch, head, token, head_dimention = 1, 5, token_count, head_dim
    dtype, device, causal = torch.float16, "cuda", True

    q = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)
    k = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)
    v = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)
        
    quantiles = [0.5, 0.2, 0.8]


    if provider == 'triton':
        function = triton_scaled_dot_product_attention
    elif provider == 'torch':
        function = F.scaled_dot_product_attention
    else:
        raise ValueError(f"Invalid provider: {provider}")

    ms, min_ms, max_ms = triton.testing.do_bench(lambda: function(q, k, v, is_causal = causal), quantiles = quantiles)
    gbps = lambda ms: ((q.numel() * q.element_size())  + (v.numel() * v.element_size()) + (k.numel() * k.element_size())) / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)


def validator(batch, head, token, head_dimention, dtype = torch.float32, device = "cuda", causal = True):
    q = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)
    k = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)
    v = torch.randn((batch, head, token, head_dimention), dtype = dtype, device = device)

    reference = F.scaled_dot_product_attention(q, k, v, is_causal = causal)
    implemented = triton_scaled_dot_product_attention(q, k, v, is_causal = causal)
    torch.testing.assert_close(reference, implemented)
    print(batch, head, token, head_dimention, "OK")

if __name__ == "__main__":

    benchmark.run(show_plots=True, save_path='.')
    exit()

    dtype = torch.float32
    # Breaks with fp16
    # dtype = torch.float16 
    validator(1, 1, 1, 256, dtype = dtype)
    validator(1, 1, 16, 256, dtype = dtype)
    validator(1, 5, 32, 256, dtype = dtype)
    validator(5, 5, 64, 256, dtype = dtype)
