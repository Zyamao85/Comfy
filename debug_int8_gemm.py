#!/usr/bin/env python3
"""
Debug script to test INT8 GEMM with simple known values.
This will help us understand what's going wrong.
"""
import torch
import sys

# Add comfy to path
sys.path.insert(0, '/Users/l_y_o/Work/ComfyUI')

from comfy.quant_ops import _int8_gemm_pytorch_fallback, _int8_gemm_triton_or_fallback

def test_simple_case():
    """Test with very simple values to see the difference"""
    device = torch.device('cuda')
    block_size = 128
    
    # Very simple case: 1 batch, small dimensions
    M, K, N = 128, 256, 256
    
    # Create simple int8 data: all ones
    input_int8 = torch.ones((M, K), dtype=torch.int8, device=device)
    weight_int8 = torch.ones((N, K), dtype=torch.int8, device=device)
    
    # Create simple scales: all 0.01
    input_scale = torch.full((M, K // block_size), 0.01, dtype=torch.float32, device=device)
    weight_scale = torch.full((N // block_size, K // block_size), 0.01, dtype=torch.float32, device=device)
    
    # No bias for simplicity
    bias = None
    
    print("=" * 80)
    print("SIMPLE TEST CASE: all ones, scales=0.01")
    print("=" * 80)
    print(f"Input shape: {input_int8.shape}, scales: {input_scale.shape}")
    print(f"Weight shape: {weight_int8.shape}, scales: {weight_scale.shape}")
    print(f"Expected: Each output element = sum(1*0.01 * 1*0.01 for k in range(K))")
    print(f"         = K * (0.01 * 0.01) = {K} * 0.0001 = {K * 0.0001}")
    print()
    
    # Method 1: Triton
    try:
        output_triton = _int8_gemm_triton_or_fallback(
            input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias, out_quant=False
        )
        print(f"Triton output sample (first 5): {output_triton[0, :5].cpu()}")
        print(f"Triton output mean: {output_triton.mean().item():.6f}")
        print(f"Triton output [0,0]: {output_triton[0, 0].item():.6f}")
    except Exception as e:
        print(f"Triton failed: {e}")
        output_triton = None
    
    # Method 2: PyTorch
    output_pytorch = _int8_gemm_pytorch_fallback(
        input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias
    )
    print(f"\nPyTorch output sample (first 5): {output_pytorch[0, :5].cpu()}")
    print(f"PyTorch output mean: {output_pytorch.mean().item():.6f}")
    print(f"PyTorch output [0,0]: {output_pytorch[0, 0].item():.6f}")
    
    if output_triton is not None:
        diff = (output_triton.float() - output_pytorch.float()).abs()
        print(f"\nDifference mean: {diff.mean().item():.6f}")
        print(f"Difference max: {diff.max().item():.6f}")
        print(f"Difference [0,0]: {diff[0, 0].item():.6f}")
    
    print("\n" + "=" * 80)


def test_scale_loading():
    """Test to see which scales are being used - WITH BIAS"""
    device = torch.device('cuda')
    block_size = 128
    
    M, K, N = 128, 256, 256
    
    # Create int8 data: all ones
    input_int8 = torch.ones((M, K), dtype=torch.int8, device=device)
    weight_int8 = torch.ones((N, K), dtype=torch.int8, device=device)
    
    # Create UNIQUE scales to trace which ones are being used
    # Input scales: [0.01, 0.02] for the two K blocks
    input_scale = torch.tensor([[0.01, 0.02]] * M, dtype=torch.float32, device=device)
    
    # Weight scales: unique value for each position
    # Shape: (N//block_size, K//block_size) = (2, 2)
    weight_scale = torch.tensor([
        [0.10, 0.20],  # N-block 0: K-block 0=0.10, K-block 1=0.20
        [0.30, 0.40],  # N-block 1: K-block 0=0.30, K-block 1=0.40
    ], dtype=torch.float32, device=device)
    
    # Add bias (small constant to not interfere with scale detection)
    bias = torch.ones(N, dtype=torch.float32, device=device) * 0.1
    
    print("=" * 80)
    print("SCALE LOADING TEST: unique scales to trace usage (WITH BIAS)")
    print("=" * 80)
    print(f"Input scales shape: {input_scale.shape}")
    print(f"  Values: [0.01, 0.02] for K-blocks [0, 1]")
    print(f"\nWeight scales shape: {weight_scale.shape}")
    print(f"  N-block 0: K-blocks [0.10, 0.20]")
    print(f"  N-block 1: K-blocks [0.30, 0.40]")
    print(f"\nBias: constant 0.1 for all outputs")
    print()
    print("For output[i, j], we should get:")
    print("  j in [0:128] (N-block 0): sum of [block0: 128*1*0.01*1*0.10, block1: 128*1*0.02*1*0.20] + bias")
    print("                           = 128*0.001 + 128*0.004 + 0.1 = 0.128 + 0.512 + 0.1 = 0.740")
    print("  j in [128:256] (N-block 1): sum of [block0: 128*1*0.01*1*0.30, block1: 128*1*0.02*1*0.40] + bias")
    print("                             = 128*0.003 + 128*0.008 + 0.1 = 0.384 + 1.024 + 0.1 = 1.508")
    print()
    
    # PyTorch reference
    output_pytorch = _int8_gemm_pytorch_fallback(
        input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias
    )
    
    print("PyTorch output (with bias):")
    print(f"  output[0, 0] (N-block 0): {output_pytorch[0, 0].item():.6f} (expected: 0.740)")
    print(f"  output[0, 128] (N-block 1): {output_pytorch[0, 128].item():.6f} (expected: 1.508)")
    print(f"  Mean of N-block 0: {output_pytorch[0, :128].mean().item():.6f}")
    print(f"  Mean of N-block 1: {output_pytorch[0, 128:].mean().item():.6f}")
    
    # Triton
    try:
        output_triton = _int8_gemm_triton_or_fallback(
            input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias, out_quant=False
        )
        
        print("\nTriton output (with bias):")
        print(f"  output[0, 0] (N-block 0): {output_triton[0, 0].item():.6f} (expected: 0.740)")
        print(f"  output[0, 128] (N-block 1): {output_triton[0, 128].item():.6f} (expected: 1.508)")
        print(f"  Mean of N-block 0: {output_triton[0, :128].mean().item():.6f}")
        print(f"  Mean of N-block 1: {output_triton[0, 128:].mean().item():.6f}")
        
        # Compare
        diff = (output_triton.float() - output_pytorch.float()).abs()
        print(f"\nDifference:")
        print(f"  [0, 0]: {diff[0, 0].item():.6f}")
        print(f"  [0, 128]: {diff[0, 128].item():.6f}")
        print(f"  Mean: {diff.mean().item():.6f}, Max: {diff.max().item():.6f}")
        
    except Exception as e:
        print(f"\nTriton failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("=" * 80)


def test_exact_failing_case():
    """Reproduce the EXACT test case that's failing"""
    device = torch.device('cuda')
    block_size = 128
    torch.manual_seed(123)
    
    batch_size = 2
    seq_len = 8
    in_features = 256
    out_features = 512
    
    print("=" * 80)
    print("EXACT FAILING TEST CASE: Reproduce test_triton_linear_from_raw_int8_and_scales")
    print("=" * 80)
    
    # Manually create int8 data and scales for input (activation)
    # Input shape: (batch_size, seq_len, in_features)
    input_int8 = torch.randint(-127, 127, (batch_size, seq_len, in_features),
                               dtype=torch.int8, device=device)
    input_scale = torch.rand(batch_size, seq_len, in_features // block_size,
                            dtype=torch.float32, device=device) * 0.1
    
    # Manually create int8 data and scales for weight
    # Weight shape: (out_features, in_features)
    weight_int8 = torch.randint(-127, 127, (out_features, in_features),
                               dtype=torch.int8, device=device)
    weight_scale = torch.rand(out_features // block_size, in_features // block_size,
                             dtype=torch.float32, device=device) * 0.1
    
    # Bias
    bias = torch.randn(out_features, dtype=torch.float32, device=device)
    
    print(f"Input shape: {input_int8.shape}")
    print(f"Input scale shape: {input_scale.shape}")
    print(f"Weight shape: {weight_int8.shape}")
    print(f"Weight scale shape: {weight_scale.shape}")
    print(f"Bias shape: {bias.shape}")
    print()
    
    # Method 1: Call INT8 GEMM via Triton/fallback
    print("Calling Triton/fallback...")
    output_triton = _int8_gemm_triton_or_fallback(
        input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias, out_quant=False
    )
    
    # Method 2: Call PyTorch INT8 GEMM fallback directly
    print("Calling PyTorch fallback...")
    output_pytorch = _int8_gemm_pytorch_fallback(
        input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias
    )
    
    # Convert all to float32 for fair comparison
    output_triton_fp32 = output_triton.to(torch.float32)
    output_pytorch_fp32 = output_pytorch.to(torch.float32)
    
    # Compare Method 1 vs Method 2: Triton vs PyTorch INT8 GEMM
    abs_diff = (output_triton_fp32 - output_pytorch_fp32).abs()
    mean_abs_diff = abs_diff.mean().item()
    max_abs_diff = abs_diff.max().item()
    
    print(f"\nComparison:")
    print(f"  Output shape: {output_triton.shape}")
    print(f"  Triton sample [0,0,:5]: {output_triton[0,0,:5].cpu()}")
    print(f"  PyTorch sample [0,0,:5]: {output_pytorch[0,0,:5].cpu()}")
    print(f"  Difference [0,0,:5]: {abs_diff[0,0,:5].cpu()}")
    print(f"\n  Mean absolute difference: {mean_abs_diff:.6f}")
    print(f"  Max absolute difference: {max_abs_diff:.6f}")
    print(f"  Test threshold: 0.001000")
    print(f"  PASS: {mean_abs_diff < 1e-3}")
    
    # Show where the largest differences are
    max_idx = abs_diff.argmax()
    max_idx_flat = max_idx.item()
    shape = abs_diff.shape
    # Convert flat index to multi-dimensional index
    idx_0 = max_idx_flat // (shape[1] * shape[2])
    idx_1 = (max_idx_flat // shape[2]) % shape[1]
    idx_2 = max_idx_flat % shape[2]
    
    print(f"\n  Max difference location: [{idx_0}, {idx_1}, {idx_2}]")
    print(f"    Triton value: {output_triton_fp32[idx_0, idx_1, idx_2].item():.6f}")
    print(f"    PyTorch value: {output_pytorch_fp32[idx_0, idx_1, idx_2].item():.6f}")
    
    # Check if there's a pattern by N-block
    print(f"\n  Difference by N-block:")
    for n_block in range(out_features // block_size):
        start = n_block * block_size
        end = (n_block + 1) * block_size
        block_diff = abs_diff[:, :, start:end].mean().item()
        print(f"    N-block {n_block} (outputs {start}:{end}): mean diff = {block_diff:.6f}")
    
    print("=" * 80)


if __name__ == "__main__":
    if torch.cuda.is_available():
        print("CUDA available, running tests...\n")
        test_simple_case()
        print("\n")
        test_scale_loading()
        print("\n")
        test_exact_failing_case()
    else:
        print("CUDA not available, skipping tests")

