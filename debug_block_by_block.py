#!/usr/bin/env python3
"""
Test each N-block individually to isolate the bug
"""
import torch
import sys
sys.path.insert(0, '/Users/l_y_o/Work/ComfyUI')

from comfy.quant_ops import _int8_gemm_pytorch_fallback, _int8_gemm_triton_or_fallback

def test_each_n_block_separately():
    """Test each N-block one at a time with unique scales"""
    device = torch.device('cuda')
    block_size = 128
    
    M, K = 128, 256
    k_blocks = K // block_size  # 2
    
    print("=" * 80)
    print("TESTING EACH N-BLOCK SEPARATELY")
    print("=" * 80)
    
    # Test 4 different N-blocks
    for n_block_idx in range(4):
        print(f"\n{'='*60}")
        print(f"Testing N-block {n_block_idx}")
        print(f"{'='*60}")
        
        N = (n_block_idx + 1) * block_size  # 128, 256, 384, 512
        n_blocks = N // block_size
        
        # Create simple int8 data: all ones
        input_int8 = torch.ones((M, K), dtype=torch.int8, device=device)
        weight_int8 = torch.ones((N, K), dtype=torch.int8, device=device)
        
        # Create UNIQUE scales for each N-block
        # Input scales: same for all tests
        input_scale = torch.tensor([[0.01, 0.02]] * M, dtype=torch.float32, device=device)
        
        # Weight scales: UNIQUE values per N-block and K-block
        # Shape: (n_blocks, k_blocks)
        weight_scale = torch.zeros(n_blocks, k_blocks, dtype=torch.float32, device=device)
        for nb in range(n_blocks):
            for kb in range(k_blocks):
                # Each scale is unique: 0.10 * (nb+1) * (kb+1)
                weight_scale[nb, kb] = 0.10 * (nb + 1) * (kb + 1)
        
        print(f"Shapes: M={M}, N={N}, K={K}")
        print(f"N-blocks: {n_blocks}, K-blocks: {k_blocks}")
        print(f"Weight scale shape: {weight_scale.shape}")
        print(f"Weight scales:")
        for nb in range(n_blocks):
            print(f"  N-block {nb}: {weight_scale[nb].tolist()}")
        
        # Expected output for each position
        # output[i, j] where j is in N-block nb should be:
        #   sum over k_blocks: 128 * input_scale[kb] * weight_scale[nb, kb]
        print(f"\nExpected output per N-block:")
        for nb in range(n_blocks):
            expected = sum(128 * 0.01 * (kb + 1) * weight_scale[nb, kb].item() 
                          for kb in range(k_blocks))
            print(f"  N-block {nb}: {expected:.6f}")
        
        # Bias
        bias = torch.ones(N, dtype=torch.float32, device=device) * 0.1
        
        # PyTorch reference
        output_pytorch = _int8_gemm_pytorch_fallback(
            input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias
        )
        
        # Triton
        output_triton = _int8_gemm_triton_or_fallback(
            input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias, out_quant=False
        )
        
        # Compare
        output_triton_fp32 = output_triton.to(torch.float32)
        diff = (output_triton_fp32 - output_pytorch).abs()
        
        print(f"\nResults:")
        print(f"  PyTorch output per N-block:")
        for nb in range(n_blocks):
            start = nb * block_size
            end = (nb + 1) * block_size
            mean_val = output_pytorch[0, start:end].mean().item()
            print(f"    N-block {nb}: {mean_val:.6f}")
        
        print(f"  Triton output per N-block:")
        for nb in range(n_blocks):
            start = nb * block_size
            end = (nb + 1) * block_size
            mean_val = output_triton_fp32[0, start:end].mean().item()
            print(f"    N-block {nb}: {mean_val:.6f}")
        
        print(f"  Difference per N-block:")
        for nb in range(n_blocks):
            start = nb * block_size
            end = (nb + 1) * block_size
            block_diff = diff[0, start:end].mean().item()
            max_diff = diff[0, start:end].max().item()
            print(f"    N-block {nb}: mean={block_diff:.6f}, max={max_diff:.6f}")
        
        print(f"  Overall: mean={diff.mean().item():.6f}, max={diff.max().item():.6f}")
        
        # Check if this configuration passes
        passes = diff.mean().item() < 1e-3
        print(f"  PASS: {passes}")
        
        if not passes:
            print(f"\n  ⚠️ FAILED! Investigating...")
            # Show specific values for the last N-block if it fails
            last_nb = n_blocks - 1
            start = last_nb * block_size
            print(f"  Last N-block ({last_nb}) first 5 outputs:")
            print(f"    PyTorch: {output_pytorch[0, start:start+5].tolist()}")
            print(f"    Triton:  {output_triton_fp32[0, start:start+5].tolist()}")
            print(f"    Diff:    {diff[0, start:start+5].tolist()}")


def test_n_block_isolation():
    """Test a single output N-block with only that N-block in the weight"""
    device = torch.device('cuda')
    block_size = 128
    
    print("\n" + "=" * 80)
    print("ISOLATED N-BLOCK TEST: Only compute one N-block at a time")
    print("=" * 80)
    
    M, K = 128, 256
    k_blocks = K // block_size
    
    for target_n_block in range(4):
        print(f"\n{'='*60}")
        print(f"Testing ONLY N-block {target_n_block} in isolation")
        print(f"{'='*60}")
        
        # Only 1 N-block
        N = block_size
        
        # Create simple int8 data
        input_int8 = torch.ones((M, K), dtype=torch.int8, device=device)
        weight_int8 = torch.ones((N, K), dtype=torch.int8, device=device)
        
        # Input scales
        input_scale = torch.tensor([[0.01, 0.02]] * M, dtype=torch.float32, device=device)
        
        # Weight scales: pretend this is N-block 'target_n_block'
        # Use unique values: 0.10 * (target_n_block+1) * (kb+1)
        weight_scale = torch.zeros(1, k_blocks, dtype=torch.float32, device=device)
        for kb in range(k_blocks):
            weight_scale[0, kb] = 0.10 * (target_n_block + 1) * (kb + 1)
        
        print(f"Weight scales (pretending to be N-block {target_n_block}): {weight_scale[0].tolist()}")
        
        # Expected
        expected = sum(128 * 0.01 * (kb + 1) * weight_scale[0, kb].item() 
                      for kb in range(k_blocks)) + 0.1
        print(f"Expected output: {expected:.6f}")
        
        # Bias
        bias = torch.ones(N, dtype=torch.float32, device=device) * 0.1
        
        # PyTorch
        output_pytorch = _int8_gemm_pytorch_fallback(
            input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias
        )
        
        # Triton
        output_triton = _int8_gemm_triton_or_fallback(
            input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias, out_quant=False
        )
        
        output_triton_fp32 = output_triton.to(torch.float32)
        diff = (output_triton_fp32 - output_pytorch).abs()
        
        print(f"PyTorch output: {output_pytorch[0, 0].item():.6f}")
        print(f"Triton output: {output_triton_fp32[0, 0].item():.6f}")
        print(f"Difference: {diff[0, 0].item():.6f}")
        print(f"Mean diff: {diff.mean().item():.6f}, Max diff: {diff.max().item():.6f}")
        print(f"PASS: {diff.mean().item() < 1e-3}")


if __name__ == "__main__":
    if torch.cuda.is_available():
        print("CUDA available, running block-by-block tests...\n")
        test_each_n_block_separately()
        test_n_block_isolation()
    else:
        print("CUDA not available, skipping tests")

