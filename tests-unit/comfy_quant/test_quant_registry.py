import unittest
import torch
import sys
import os

# Add comfy to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

def has_gpu():
    return torch.cuda.is_available()

from comfy.cli_args import args
if not has_gpu():
    args.cpu = True

from comfy.quant_ops import (
    QuantizedTensor, 
    TensorCoreFP8Layout, 
    BlockWiseINT8Layout,
    _int8_gemm_pytorch_fallback,
    _int8_gemm_triton_or_fallback
)

# set TRITON_SKIP_AUTOTUNING=1 to skip autotuning
os.environ['TRITON_SKIP_AUTOTUNING'] = '1'

class TestQuantizedTensor(unittest.TestCase):
    """Test the QuantizedTensor subclass with FP8 layout"""

    def test_creation(self):
        """Test creating a QuantizedTensor with TensorCoreFP8Layout"""
        fp8_data = torch.randn(256, 128, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = torch.tensor(2.0)
        layout_params = {'scale': scale, 'orig_dtype': torch.bfloat16}

        qt = QuantizedTensor(fp8_data, "TensorCoreFP8Layout", layout_params)

        self.assertIsInstance(qt, QuantizedTensor)
        self.assertEqual(qt.shape, (256, 128))
        self.assertEqual(qt.dtype, torch.float8_e4m3fn)
        self.assertEqual(qt._layout_params['scale'], scale)
        self.assertEqual(qt._layout_params['orig_dtype'], torch.bfloat16)
        self.assertEqual(qt._layout_type, "TensorCoreFP8Layout")

    def test_dequantize(self):
        """Test explicit dequantization"""

        fp8_data = torch.ones(10, 20, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = torch.tensor(3.0)
        layout_params = {'scale': scale, 'orig_dtype': torch.float32}

        qt = QuantizedTensor(fp8_data, "TensorCoreFP8Layout", layout_params)
        dequantized = qt.dequantize()

        self.assertEqual(dequantized.dtype, torch.float32)
        self.assertTrue(torch.allclose(dequantized, torch.ones(10, 20) * 3.0, rtol=0.1))

    def test_from_float(self):
        """Test creating QuantizedTensor from float tensor"""
        float_tensor = torch.randn(64, 32, dtype=torch.float32)
        scale = torch.tensor(1.5)

        qt = QuantizedTensor.from_float(
            float_tensor,
            "TensorCoreFP8Layout",
            scale=scale,
            dtype=torch.float8_e4m3fn
        )

        self.assertIsInstance(qt, QuantizedTensor)
        self.assertEqual(qt.dtype, torch.float8_e4m3fn)
        self.assertEqual(qt.shape, (64, 32))

        # Verify dequantization gives approximately original values
        dequantized = qt.dequantize()
        mean_rel_error = ((dequantized - float_tensor).abs() / (float_tensor.abs() + 1e-6)).mean()
        self.assertLess(mean_rel_error, 0.1)


class TestGenericUtilities(unittest.TestCase):
    """Test generic utility operations"""

    def test_detach(self):
        """Test detach operation on quantized tensor"""
        fp8_data = torch.randn(10, 20, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = torch.tensor(1.5)
        layout_params = {'scale': scale, 'orig_dtype': torch.float32}
        qt = QuantizedTensor(fp8_data, "TensorCoreFP8Layout", layout_params)

        # Detach should return a new QuantizedTensor
        qt_detached = qt.detach()

        self.assertIsInstance(qt_detached, QuantizedTensor)
        self.assertEqual(qt_detached.shape, qt.shape)
        self.assertEqual(qt_detached._layout_type, "TensorCoreFP8Layout")

    def test_clone(self):
        """Test clone operation on quantized tensor"""
        fp8_data = torch.randn(10, 20, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = torch.tensor(1.5)
        layout_params = {'scale': scale, 'orig_dtype': torch.float32}
        qt = QuantizedTensor(fp8_data, "TensorCoreFP8Layout", layout_params)

        # Clone should return a new QuantizedTensor
        qt_cloned = qt.clone()

        self.assertIsInstance(qt_cloned, QuantizedTensor)
        self.assertEqual(qt_cloned.shape, qt.shape)
        self.assertEqual(qt_cloned._layout_type, "TensorCoreFP8Layout")

        # Verify it's a deep copy
        self.assertIsNot(qt_cloned._qdata, qt._qdata)

    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_to_device(self):
        """Test device transfer"""
        fp8_data = torch.randn(10, 20, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = torch.tensor(1.5)
        layout_params = {'scale': scale, 'orig_dtype': torch.float32}
        qt = QuantizedTensor(fp8_data, "TensorCoreFP8Layout", layout_params)

        # Moving to same device should work (CPU to CPU)
        qt_cpu = qt.to('cpu')

        self.assertIsInstance(qt_cpu, QuantizedTensor)
        self.assertEqual(qt_cpu.device.type, 'cpu')
        self.assertEqual(qt_cpu._layout_params['scale'].device.type, 'cpu')


class TestTensorCoreFP8Layout(unittest.TestCase):
    """Test the TensorCoreFP8Layout implementation"""

    def test_quantize(self):
        """Test quantization method"""
        float_tensor = torch.randn(32, 64, dtype=torch.float32)
        scale = torch.tensor(1.5)

        qdata, layout_params = TensorCoreFP8Layout.quantize(
            float_tensor,
            scale=scale,
            dtype=torch.float8_e4m3fn
        )

        self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
        self.assertEqual(qdata.shape, float_tensor.shape)
        self.assertIn('scale', layout_params)
        self.assertIn('orig_dtype', layout_params)
        self.assertEqual(layout_params['orig_dtype'], torch.float32)

    def test_dequantize(self):
        """Test dequantization method"""
        float_tensor = torch.ones(10, 20, dtype=torch.float32) * 3.0
        scale = torch.tensor(1.0)

        qdata, layout_params = TensorCoreFP8Layout.quantize(
            float_tensor,
            scale=scale,
            dtype=torch.float8_e4m3fn
        )

        dequantized = TensorCoreFP8Layout.dequantize(qdata, **layout_params)

        # Should approximately match original
        self.assertTrue(torch.allclose(dequantized, float_tensor, rtol=0.1, atol=0.1))


class TestFallbackMechanism(unittest.TestCase):
    """Test fallback for unsupported operations"""

    def test_unsupported_op_dequantizes(self):
        """Test that unsupported operations fall back to dequantization"""
        # Set seed for reproducibility
        torch.manual_seed(42)

        # Create quantized tensor
        a_fp32 = torch.randn(10, 20, dtype=torch.float32)
        scale = torch.tensor(1.0)
        a_q = QuantizedTensor.from_float(
            a_fp32,
            "TensorCoreFP8Layout",
            scale=scale,
            dtype=torch.float8_e4m3fn
        )

        # Call an operation that doesn't have a registered handler
        # For example, torch.abs
        result = torch.abs(a_q)

        # Should work via fallback (dequantize → abs → return)
        self.assertNotIsInstance(result, QuantizedTensor)
        expected = torch.abs(a_fp32)
        # FP8 introduces quantization error, so use loose tolerance
        mean_error = (result - expected).abs().mean()
        self.assertLess(mean_error, 0.05, f"Mean error {mean_error:.4f} is too large")


class TestBlockWiseINT8Layout(unittest.TestCase):
    """Test the BlockWiseINT8Layout implementation"""

    def test_weight_quantize_dequantize(self):
        """Test weight quantization and dequantization"""
        # Create a weight tensor (M, N) with dimensions divisible by 128
        weight = torch.randn(256, 512, dtype=torch.float32)
        block_size = 128
        
        # Quantize as weight
        qdata, layout_params = BlockWiseINT8Layout.quantize(
            weight,
            block_size=block_size,
            is_weight=True
        )
        
        # Check quantized data
        self.assertEqual(qdata.dtype, torch.int8)
        self.assertEqual(qdata.shape, weight.shape)
        
        # Check scale shape: (M//block_size, N//block_size)
        expected_scale_shape = (256 // block_size, 512 // block_size)
        self.assertEqual(layout_params['scale'].shape, expected_scale_shape)
        self.assertEqual(layout_params['block_size'], block_size)
        self.assertTrue(layout_params['is_weight'])
        self.assertEqual(layout_params['orig_dtype'], torch.float32)
        
        # Dequantize
        dequantized = BlockWiseINT8Layout.dequantize(qdata, **layout_params)
        
        # Check reconstruction quality
        self.assertEqual(dequantized.dtype, torch.float32)
        self.assertEqual(dequantized.shape, weight.shape)
        
        # INT8 has limited precision, so we use a relaxed tolerance
        max_error = (dequantized - weight).abs().max()
        mean_error = (dequantized - weight).abs().mean()
        self.assertLess(mean_error, 0.1)  # Mean error should be reasonable for INT8

    def test_activation_quantize_dequantize(self):
        """Test activation quantization and dequantization"""
        # Create an activation tensor with batch dimensions
        activation = torch.randn(4, 16, 512, dtype=torch.float32)
        block_size = 128
        
        # Quantize as activation
        qdata, layout_params = BlockWiseINT8Layout.quantize(
            activation,
            block_size=block_size,
            is_weight=False
        )
        
        # Check quantized data
        self.assertEqual(qdata.dtype, torch.int8)
        self.assertEqual(qdata.shape, activation.shape)
        
        # Check scale shape: (*batch_dims, K//block_size)
        expected_scale_shape = (4, 16, 512 // block_size)
        self.assertEqual(layout_params['scale'].shape, expected_scale_shape)
        self.assertEqual(layout_params['block_size'], block_size)
        self.assertFalse(layout_params['is_weight'])
        
        # Dequantize
        dequantized = BlockWiseINT8Layout.dequantize(qdata, **layout_params)
        
        # Check reconstruction
        self.assertEqual(dequantized.shape, activation.shape)
        mean_error = (dequantized - activation).abs().mean()
        self.assertLess(mean_error, 0.1)

    def test_quantized_tensor_creation(self):
        """Test creating QuantizedTensor with BlockWiseINT8Layout"""
        weight = torch.randn(256, 512, dtype=torch.float32)
        
        qt = QuantizedTensor.from_float(
            weight,
            "BlockWiseINT8Layout",
            block_size=128,
            is_weight=True
        )
        
        self.assertIsInstance(qt, QuantizedTensor)
        self.assertEqual(qt.dtype, torch.int8)
        self.assertEqual(qt.shape, weight.shape)
        self.assertEqual(qt._layout_type, "BlockWiseINT8Layout")
        
        # Test dequantization
        dequantized = qt.dequantize()
        self.assertEqual(dequantized.dtype, torch.float32)
        mean_error = (dequantized - weight).abs().mean()
        self.assertLess(mean_error, 0.1)


class TestBlockWiseINT8Operations(unittest.TestCase):
    """Test operations with BlockWiseINT8 quantized tensors"""

    def test_linear_operation(self):
        """Test linear operation with quantized weight and activation"""
        torch.manual_seed(42)
        
        # Create test data
        batch_size = 4
        seq_len = 16
        in_features = 256
        out_features = 512
        block_size = 128
        
        # Input activation
        input_fp32 = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32)
        
        # Weight (note: linear expects weight as (out_features, in_features))
        weight_fp32 = torch.randn(out_features, in_features, dtype=torch.float32)
        bias = torch.randn(out_features, dtype=torch.float32)
        
        # Quantize both
        input_q = QuantizedTensor.from_float(
            input_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=False
        )
        
        weight_q = QuantizedTensor.from_float(
            weight_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=True
        )
        
        # Compute quantized linear
        output_q = torch.nn.functional.linear(input_q, weight_q, bias)
        
        # Compute reference (full precision)
        output_ref = torch.nn.functional.linear(input_fp32, weight_fp32, bias)
        
        # Compare results
        self.assertEqual(output_q.shape, output_ref.shape)
        
        # INT8 quantization introduces error, but should be reasonable
        mean_rel_error = ((output_q - output_ref).abs() / (output_ref.abs() + 1e-6)).mean()
        self.assertLess(mean_rel_error, 0.2)  # 20% relative error tolerance

    def test_clone_operation(self):
        """Test clone operation on INT8 quantized tensor"""
        weight = torch.randn(256, 512, dtype=torch.float32)
        
        qt = QuantizedTensor.from_float(
            weight,
            "BlockWiseINT8Layout",
            block_size=128,
            is_weight=True
        )
        
        qt_cloned = qt.clone()
        
        self.assertIsInstance(qt_cloned, QuantizedTensor)
        self.assertEqual(qt_cloned.shape, qt.shape)
        self.assertEqual(qt_cloned._layout_type, "BlockWiseINT8Layout")
        self.assertIsNot(qt_cloned._qdata, qt._qdata)

    def test_detach_operation(self):
        """Test detach operation on INT8 quantized tensor"""
        weight = torch.randn(256, 512, dtype=torch.float32)
        
        qt = QuantizedTensor.from_float(
            weight,
            "BlockWiseINT8Layout",
            block_size=128,
            is_weight=True
        )
        
        qt_detached = qt.detach()
        
        self.assertIsInstance(qt_detached, QuantizedTensor)
        self.assertEqual(qt_detached.shape, qt.shape)
        self.assertEqual(qt_detached._layout_type, "BlockWiseINT8Layout")

    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_device_transfer(self):
        """Test moving INT8 quantized tensor to different devices"""
        weight = torch.randn(256, 512, dtype=torch.float32)
        
        qt = QuantizedTensor.from_float(
            weight,
            "BlockWiseINT8Layout",
            block_size=128,
            is_weight=True
        )
        
        # Move to CPU (should be no-op if already on CPU)
        qt_cpu = qt.to('cpu')
        
        self.assertIsInstance(qt_cpu, QuantizedTensor)
        self.assertEqual(qt_cpu.device.type, 'cpu')
        self.assertEqual(qt_cpu._layout_params['scale'].device.type, 'cpu')

    def test_mixed_precision_fallback(self):
        """Test mixed precision: quantized weight with float input"""
        torch.manual_seed(42)
        
        input_fp32 = torch.randn(4, 256, dtype=torch.float32)
        weight_fp32 = torch.randn(512, 256, dtype=torch.float32)
        
        # Only quantize weight
        weight_q = QuantizedTensor.from_float(
            weight_fp32,
            "BlockWiseINT8Layout",
            block_size=128,
            is_weight=True
        )
        
        # Linear with float input and quantized weight
        output = torch.nn.functional.linear(input_fp32, weight_q)
        
        # Should work via fallback
        output_ref = torch.nn.functional.linear(input_fp32, weight_fp32)
        
        # With mixed precision fallback (dequantize weight), error should be small
        mean_error = (output - output_ref).abs().mean()
        self.assertLess(mean_error, 0.3)


class TestBlockWiseINT8EdgeCases(unittest.TestCase):
    """Test edge cases and error handling for INT8 quantization"""

    def test_dimension_alignment(self):
        """Test that dimensions must be divisible by block_size"""
        # Try to quantize with misaligned dimensions
        weight = torch.randn(200, 300, dtype=torch.float32)  # Not divisible by 128
        
        with self.assertRaises(AssertionError):
            BlockWiseINT8Layout.quantize(weight, block_size=128, is_weight=True)

    def test_weight_must_be_2d(self):
        """Test that weight quantization requires 2D tensors"""
        weight_3d = torch.randn(4, 256, 512, dtype=torch.float32)
        
        with self.assertRaises(AssertionError):
            BlockWiseINT8Layout.quantize(weight_3d, block_size=128, is_weight=True)

    def test_different_block_sizes(self):
        """Test quantization with different block sizes"""
        for block_size in [64, 128, 256]:
            weight = torch.randn(512, 512, dtype=torch.float32)
            
            qdata, layout_params = BlockWiseINT8Layout.quantize(
                weight,
                block_size=block_size,
                is_weight=True
            )
            
            expected_scale_shape = (512 // block_size, 512 // block_size)
            self.assertEqual(layout_params['scale'].shape, expected_scale_shape)
            
            # Verify dequantization works
            dequantized = BlockWiseINT8Layout.dequantize(qdata, **layout_params)
            self.assertEqual(dequantized.shape, weight.shape)


class TestBlockWiseINT8Precision(unittest.TestCase):
    """Precision tests for BlockWiseINT8Layout operations"""

    def test_weight_quantization_matches_manual_calculation(self):
        """Test that weight quantization matches manual PyTorch calculation"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        torch.manual_seed(42)
        
        M, N = 256, 512
        block_size = 128
        weight = torch.randn(M, N, dtype=torch.float32, device=device)
        
        # Manual PyTorch calculation for weight quantization
        # Weight shape: (M, N), blocks: (M//block_size, N//block_size)
        weight_reshaped = weight.reshape(M // block_size, block_size, N // block_size, block_size)
        weight_blocks = weight_reshaped.permute(0, 2, 1, 3)  # (M//bs, N//bs, bs, bs)
        
        # Calculate scale per block: amax / 127.0
        amax = weight_blocks.abs().amax(dim=(2, 3), keepdim=False)  # (M//bs, N//bs)
        scale_manual = amax / 127.0
        scale_manual = torch.maximum(scale_manual, torch.tensor(1e-8, device=device, dtype=weight.dtype))
        
        # Quantize: divide by scale and clamp to [-127, 127]
        weight_blocks_scaled = weight_blocks / scale_manual.unsqueeze(-1).unsqueeze(-1)
        int8_manual = torch.clamp(weight_blocks_scaled, -127.0, 127.0).to(torch.int8)
        int8_manual = int8_manual.permute(0, 2, 1, 3).reshape(M, N)
        
        # Use BlockWiseINT8Layout.quantize
        qdata, layout_params = BlockWiseINT8Layout.quantize(
            weight,
            block_size=block_size,
            is_weight=True
        )
        
        # Compare int8 values
        self.assertEqual(qdata.shape, int8_manual.shape)
        self.assertEqual(qdata.dtype, torch.int8)
        matches = (qdata == int8_manual).float().mean().item()
        self.assertGreater(matches, 0.95, f"Only {matches*100:.2f}% of int8 values match")
        
        # Compare scales
        self.assertEqual(layout_params['scale'].shape, scale_manual.shape)
        scale_diff = (layout_params['scale'] - scale_manual).abs().mean().item()
        scale_rel_diff = (scale_diff / (scale_manual.abs().mean().item() + 1e-8))
        self.assertLess(scale_rel_diff, 0.01, f"Scale relative difference too high: {scale_rel_diff}")

    def test_activation_quantization_matches_manual_calculation(self):
        """Test that activation quantization matches manual PyTorch calculation"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        torch.manual_seed(42)
        
        batch_size = 4
        seq_len = 16
        K = 512
        block_size = 128
        activation = torch.randn(batch_size, seq_len, K, dtype=torch.float32, device=device)
        
        # Manual PyTorch calculation for activation quantization
        # Activation shape: (*batch_dims, K), scale shape: (*batch_dims, K//block_size)
        orig_shape = activation.shape
        batch_dims = orig_shape[:-1]
        
        # Reshape to expose blocks in last dimension
        activation_reshaped = activation.reshape(*batch_dims, K // block_size, block_size)
        
        # Calculate scale per block: amax / 127.0
        amax = activation_reshaped.abs().amax(dim=-1, keepdim=False)  # (*batch_dims, K//block_size)
        scale_manual = amax / 127.0
        scale_manual = torch.maximum(scale_manual, torch.tensor(1e-8, device=device, dtype=activation.dtype))
        
        # Quantize: divide by scale and clamp to [-127, 127]
        activation_scaled = activation_reshaped / scale_manual.unsqueeze(-1)
        int8_manual = torch.clamp(activation_scaled, -127.0, 127.0).to(torch.int8)
        int8_manual = int8_manual.reshape(orig_shape)
        
        # Use BlockWiseINT8Layout.quantize
        qdata, layout_params = BlockWiseINT8Layout.quantize(
            activation,
            block_size=block_size,
            is_weight=False
        )
        
        # Compare int8 values
        self.assertEqual(qdata.shape, int8_manual.shape)
        self.assertEqual(qdata.dtype, torch.int8)
        matches = (qdata == int8_manual).float().mean().item()
        self.assertGreater(matches, 0.95, f"Only {matches*100:.2f}% of int8 values match")
        
        # Compare scales
        self.assertEqual(layout_params['scale'].shape, scale_manual.shape)
        scale_diff = (layout_params['scale'] - scale_manual).abs().mean().item()
        scale_rel_diff = (scale_diff / (scale_manual.abs().mean().item() + 1e-8))
        self.assertLess(scale_rel_diff, 0.01, f"Scale relative difference too high: {scale_rel_diff}")

    def test_dequantization_matches_manual_calculation(self):
        """Test that dequantization matches manual PyTorch calculation"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        torch.manual_seed(42)
        
        # Test weight dequantization
        M, N = 256, 512
        block_size = 128
        weight = torch.randn(M, N, dtype=torch.float32, device=device)
        
        # Quantize
        qdata, layout_params = BlockWiseINT8Layout.quantize(
            weight,
            block_size=block_size,
            is_weight=True
        )
        
        # Manual dequantization for weight
        scale = layout_params['scale']  # (M//bs, N//bs)
        int8_data = qdata  # (M, N)
        orig_dtype = layout_params['orig_dtype']
        
        # Reshape to blocks
        int8_reshaped = int8_data.reshape(M // block_size, block_size, N // block_size, block_size)
        int8_blocks = int8_reshaped.permute(0, 2, 1, 3)  # (M//bs, N//bs, bs, bs)
        
        # Dequantize: int8 * scale (no division by 127)
        fp_blocks = int8_blocks.to(orig_dtype) * scale.unsqueeze(-1).unsqueeze(-1)
        dequant_manual = fp_blocks.permute(0, 2, 1, 3).reshape(M, N)
        
        # Use BlockWiseINT8Layout.dequantize
        dequant_layout = BlockWiseINT8Layout.dequantize(qdata, **layout_params)
        
        # Compare
        diff = (dequant_layout - dequant_manual).abs().max().item()
        self.assertLess(diff, 1e-5, f"Dequantization differs by {diff}")
        
        # Test activation dequantization
        batch_size = 4
        seq_len = 16
        K = 512
        activation = torch.randn(batch_size, seq_len, K, dtype=torch.float32, device=device)
        
        qdata_act, layout_params_act = BlockWiseINT8Layout.quantize(
            activation,
            block_size=block_size,
            is_weight=False
        )
        
        # Manual dequantization for activation
        scale_act = layout_params_act['scale']  # (batch_size, seq_len, K//bs)
        int8_data_act = qdata_act  # (batch_size, seq_len, K)
        orig_dtype_act = layout_params_act['orig_dtype']
        
        # Reshape
        int8_reshaped_act = int8_data_act.reshape(batch_size, seq_len, K // block_size, block_size)
        # Dequantize: int8 * scale (no division by 127)
        fp_blocks_act = int8_reshaped_act.to(orig_dtype_act) * scale_act.unsqueeze(-1)
        dequant_manual_act = fp_blocks_act.reshape(batch_size, seq_len, K)
        
        # Use BlockWiseINT8Layout.dequantize
        dequant_layout_act = BlockWiseINT8Layout.dequantize(qdata_act, **layout_params_act)
        
        # Compare
        diff_act = (dequant_layout_act - dequant_manual_act).abs().max().item()
        self.assertLess(diff_act, 1e-5, f"Activation dequantization differs by {diff_act}")

    def test_triton_linear_matches_pytorch_fallback(self):
        """Test that Triton kernel INT8 GEMM matches PyTorch INT8 GEMM fallback"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        torch.manual_seed(42)
        
        batch_size = 4
        seq_len = 16
        in_features = 512
        out_features = 1024
        block_size = 128
        
        # Create original float tensors
        input_fp = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32, device=device)
        weight_fp = torch.randn(out_features, in_features, dtype=torch.float32, device=device)
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Quantize to get int8 data and scales
        input_q = QuantizedTensor.from_float(
            input_fp,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=False
        )
        
        weight_q = QuantizedTensor.from_float(
            weight_fp,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=True
        )
        
        # Extract int8 data and scales
        a_int8, a_scale, _, _ = BlockWiseINT8Layout.get_plain_tensors(input_q)
        b_int8, b_scale, _, _ = BlockWiseINT8Layout.get_plain_tensors(weight_q)
        
        # Call Triton/fallback version (will use Triton on GPU if available)
        output_triton = _int8_gemm_triton_or_fallback(
            a_int8, a_scale, b_int8, b_scale, block_size, bias=bias, out_quant=False
        )
        
        # Call PyTorch fallback directly
        output_pytorch = _int8_gemm_pytorch_fallback(
            a_int8, a_scale, b_int8, b_scale, block_size, bias=bias
        )
        
        # Convert both to float32 for fair comparison (Triton outputs float16, PyTorch outputs float32)
        output_triton_fp32 = output_triton.to(torch.float32)
        output_pytorch_fp32 = output_pytorch.to(torch.float32)
        
        # These should match very closely (same int8 inputs, same computation)
        abs_diff = (output_triton_fp32 - output_pytorch_fp32).abs()
        mean_abs_diff = abs_diff.mean().item()
        max_abs_diff = abs_diff.max().item()
        
        # Use relative error to account for float16 precision limits
        rel_diff = abs_diff / (output_pytorch_fp32.abs() + 1e-6)
        mean_rel_diff = rel_diff.mean().item()
        
        # Since both compute the same INT8 GEMM from same inputs, differences should be tiny
        self.assertLess(mean_rel_diff, 1e-3, 
                       f"Triton and PyTorch INT8 GEMM differ too much: mean_rel={mean_rel_diff:.6f}, mean_abs={mean_abs_diff:.6f}, max={max_abs_diff:.6f}")

    def test_triton_linear_from_raw_int8_and_scales(self):
        """Test INT8 GEMM from manually created int8 data and scales - compare 3 methods"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        if not has_gpu():
            self.skipTest("This test requires GPU (Triton kernels)")
        torch.manual_seed(123)
        
        batch_size = 2
        seq_len = 8
        in_features = 256
        out_features = 512
        block_size = 128
        
        # Manually create int8 data and scales for input (activation)
        # Input shape: (batch_size, seq_len, in_features)
        input_int8 = torch.randint(-127, 127, (batch_size, seq_len, in_features), 
                                   dtype=torch.int8, device=device)
        input_scale = torch.rand(batch_size, seq_len, in_features // block_size, 
                                dtype=torch.float32, device=device) * 0.1
        
        input_layout_params = {
            'scale': input_scale,
            'block_size': block_size,
            'is_weight': False,
            'orig_dtype': torch.float32
        }
        input_q = QuantizedTensor(input_int8, "BlockWiseINT8Layout", input_layout_params)
        
        # Manually create int8 data and scales for weight
        # Weight shape: (out_features, in_features)
        weight_int8 = torch.randint(-127, 127, (out_features, in_features),
                                   dtype=torch.int8, device=device)
        weight_scale = torch.rand(out_features // block_size, in_features // block_size,
                                 dtype=torch.float32, device=device) * 0.1
        
        weight_layout_params = {
            'scale': weight_scale,
            'block_size': block_size,
            'is_weight': True,
            'orig_dtype': torch.float32
        }
        weight_q = QuantizedTensor(weight_int8, "BlockWiseINT8Layout", weight_layout_params)
        
        # Bias
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Method 1: Call INT8 GEMM via Triton/fallback
        output_triton = _int8_gemm_triton_or_fallback(
            input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias, out_quant=False
        )
        
        # Method 2: Call PyTorch INT8 GEMM fallback directly
        output_pytorch = _int8_gemm_pytorch_fallback(
            input_int8, input_scale, weight_int8, weight_scale, block_size, bias=bias
        )
        
        # Method 3: Dequantize and use standard torch.nn.functional.linear
        input_dequant = input_q.dequantize()
        weight_dequant = weight_q.dequantize()
        output_dequant = torch.nn.functional.linear(input_dequant, weight_dequant, bias)
        
        # Convert all to float32 for fair comparison
        output_triton_fp32 = output_triton.to(torch.float32)
        output_pytorch_fp32 = output_pytorch.to(torch.float32)
        output_dequant_fp32 = output_dequant.to(torch.float32)
        
        # Compare Method 1 vs Method 2: Triton vs PyTorch INT8 GEMM
        self.assertEqual(output_triton.shape, output_pytorch.shape)
        abs_diff_12 = (output_triton_fp32 - output_pytorch_fp32).abs()
        mean_abs_diff_12 = abs_diff_12.mean().item()
        max_abs_diff_12 = abs_diff_12.max().item()
        
        # Use relative error since Triton outputs float16 which has limited precision for large values
        rel_diff_12 = abs_diff_12 / (output_pytorch_fp32.abs() + 1e-6)
        mean_rel_diff_12 = rel_diff_12.mean().item()
        
        # Same int8 data → both INT8 GEMMs should produce nearly identical results
        # Use 0.1% relative error tolerance to account for float16 precision limits
        self.assertLess(mean_rel_diff_12, 1e-3, 
                       f"Triton and PyTorch INT8 GEMM differ: mean_rel={mean_rel_diff_12:.6f}, mean_abs={mean_abs_diff_12:.6f}, max_abs={max_abs_diff_12:.6f}")
        
        # Compare Method 1 vs Method 3: Triton INT8 GEMM vs Dequant+Float Linear
        self.assertEqual(output_triton.shape, output_dequant.shape)
        abs_diff_13 = (output_triton_fp32 - output_dequant_fp32).abs()
        mean_abs_diff_13 = abs_diff_13.mean().item()
        max_abs_diff_13 = abs_diff_13.max().item()
        
        # Use relative error for float16 precision limits
        rel_diff_13 = abs_diff_13 / (output_dequant_fp32.abs() + 1e-6)
        mean_rel_diff_13 = rel_diff_13.mean().item()
        
        # INT8 GEMM should match dequant+float linear (both compute the same thing)
        self.assertLess(mean_rel_diff_13, 1e-3,
                       f"Triton INT8 GEMM and dequant+float differ: mean_rel={mean_rel_diff_13:.6f}, mean_abs={mean_abs_diff_13:.6f}, max_abs={max_abs_diff_13:.6f}")
        
        # Compare Method 2 vs Method 3: PyTorch INT8 GEMM vs Dequant+Float Linear
        abs_diff_23 = (output_pytorch_fp32 - output_dequant_fp32).abs()
        mean_abs_diff_23 = abs_diff_23.mean().item()
        max_abs_diff_23 = abs_diff_23.max().item()
        
        # Use relative error
        rel_diff_23 = abs_diff_23 / (output_dequant_fp32.abs() + 1e-6)
        mean_rel_diff_23 = rel_diff_23.mean().item()
        
        # PyTorch INT8 GEMM should also match dequant+float linear
        self.assertLess(mean_rel_diff_23, 1e-3,
                       f"PyTorch INT8 GEMM and dequant+float differ: mean_rel={mean_rel_diff_23:.6f}, mean_abs={mean_abs_diff_23:.6f}, max_abs={max_abs_diff_23:.6f}")

    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_triton_vs_pytorch_linear_implementation(self):
        """Compare Triton kernel vs PyTorch fallback implementation directly"""
        torch.manual_seed(42)
        device = torch.device('cuda')
        
        batch_size = 8
        seq_len = 32
        in_features = 1024
        out_features = 2048
        block_size = 128
        
        # Create test data
        input_fp = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32, device=device)
        weight_fp = torch.randn(out_features, in_features, dtype=torch.float32, device=device)
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Quantize
        input_q = QuantizedTensor.from_float(input_fp, "BlockWiseINT8Layout", 
                                            block_size=block_size, is_weight=False)
        weight_q = QuantizedTensor.from_float(weight_fp, "BlockWiseINT8Layout",
                                             block_size=block_size, is_weight=True)
        
        # Extract quantized data
        a_int8, a_scale, a_block_size, _ = BlockWiseINT8Layout.get_plain_tensors(input_q)
        b_int8, b_scale, b_block_size, _ = BlockWiseINT8Layout.get_plain_tensors(weight_q)
        
        # Call Triton version (via _int8_gemm_triton_or_fallback)
        # Note: This may still use Triton for quant fusion even with out_quant=False
        output_triton = _int8_gemm_triton_or_fallback(
            a_int8, a_scale, b_int8, b_scale, block_size, bias=bias, out_quant=False
        )
        
        # Call PyTorch fallback directly
        output_pytorch = _int8_gemm_pytorch_fallback(
            a_int8, a_scale, b_int8, b_scale, block_size, bias=bias
        )
        
        # Compare Triton vs PyTorch fallback implementations
        triton_pytorch_diff = (output_triton - output_pytorch).abs().mean().item()
        
        # These should match very closely since both compute the same operation
        self.assertLess(triton_pytorch_diff, 1e-2, 
                       f"Triton and PyTorch implementations differ: {triton_pytorch_diff}")
        
        # Also test via high-level API (which may return quantized output)
        output_api = torch.nn.functional.linear(input_q, weight_q, bias)
        if isinstance(output_api, QuantizedTensor):
            output_api_dequant = output_api.dequantize()
        else:
            output_api_dequant = output_api
        
        # Compare API with PyTorch fallback (more lenient since API might use different path)
        api_pytorch_diff = (output_api_dequant - output_pytorch).abs().mean().item()
        self.assertLess(api_pytorch_diff, 0.5,
                       f"API and PyTorch implementations differ: {api_pytorch_diff}")

    def test_int8_gemm_with_block_size_128(self):
        """Test INT8 GEMM with block_size=128 (standard size for Triton kernels)"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        torch.manual_seed(42)
        
        batch_size = 4
        seq_len = 16
        in_features = 512
        out_features = 512
        block_size = 128
        
        # Create test data
        input_fp = torch.randn(batch_size, seq_len, in_features, 
                              dtype=torch.float32, device=device)
        weight_fp = torch.randn(out_features, in_features,
                               dtype=torch.float32, device=device)
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Quantize to get int8 data
        input_q = QuantizedTensor.from_float(
            input_fp, "BlockWiseINT8Layout",
            block_size=block_size, is_weight=False
        )
        weight_q = QuantizedTensor.from_float(
            weight_fp, "BlockWiseINT8Layout",
            block_size=block_size, is_weight=True
        )
        
        # Extract int8 and scales
        a_int8, a_scale, _, _ = BlockWiseINT8Layout.get_plain_tensors(input_q)
        b_int8, b_scale, _, _ = BlockWiseINT8Layout.get_plain_tensors(weight_q)
        
        # Run Triton/fallback INT8 GEMM
        output_triton = _int8_gemm_triton_or_fallback(
            a_int8, a_scale, b_int8, b_scale, block_size, bias=bias, out_quant=False
        )
        
        # Run PyTorch INT8 GEMM fallback
        output_pytorch = _int8_gemm_pytorch_fallback(
            a_int8, a_scale, b_int8, b_scale, block_size, bias=bias
        )
        
        # Convert both to float32 for fair comparison (Triton outputs float16, PyTorch outputs float32)
        output_triton_fp32 = output_triton.to(torch.float32)
        output_pytorch_fp32 = output_pytorch.to(torch.float32)
        
        # Compare using relative error
        abs_diff = (output_triton_fp32 - output_pytorch_fp32).abs()
        mean_abs_diff = abs_diff.mean().item()
        rel_diff = abs_diff / (output_pytorch_fp32.abs() + 1e-6)
        mean_rel_diff = rel_diff.mean().item()
        
        self.assertLess(mean_rel_diff, 1e-3,
                       f"Triton and PyTorch INT8 GEMM differ: mean_rel={mean_rel_diff:.6f}, mean_abs={mean_abs_diff:.6f}")

    def test_end_to_end_quantization_accuracy(self):
        """Test end-to-end: quantize → INT8 GEMM → output accuracy vs float baseline"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        torch.manual_seed(42)
        
        batch_size = 4
        seq_len = 16
        in_features = 512
        out_features = 1024
        block_size = 128
        
        # Create float tensors
        input_fp = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32, device=device)
        weight_fp = torch.randn(out_features, in_features, dtype=torch.float32, device=device)
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Float baseline
        output_float = torch.nn.functional.linear(input_fp, weight_fp, bias)
        
        # Quantize → INT8 GEMM path
        input_q = QuantizedTensor.from_float(input_fp, "BlockWiseINT8Layout",
                                            block_size=block_size, is_weight=False)
        weight_q = QuantizedTensor.from_float(weight_fp, "BlockWiseINT8Layout",
                                             block_size=block_size, is_weight=True)
        
        # Get int8 data and scales
        a_int8, a_scale, _, _ = BlockWiseINT8Layout.get_plain_tensors(input_q)
        b_int8, b_scale, _, _ = BlockWiseINT8Layout.get_plain_tensors(weight_q)
        
        # Run INT8 GEMM
        output_int8 = _int8_gemm_triton_or_fallback(
            a_int8, a_scale, b_int8, b_scale, block_size, bias=bias, out_quant=False
        )
        
        # Convert to float32 for fair comparison (Triton outputs float16)
        output_int8_fp32 = output_int8.to(torch.float32)
        output_float_fp32 = output_float.to(torch.float32)
        
        # Compare with float baseline
        abs_error = (output_int8_fp32 - output_float_fp32).abs()
        mean_abs_error = abs_error.mean().item()
        rel_error = abs_error / (output_float_fp32.abs() + 1e-6)
        mean_rel_error = rel_error.mean().item()
        
        # This error is from quantization, not from INT8 GEMM implementation
        # INT8 quantization can have ~5-20% relative error depending on data distribution
        self.assertLess(mean_rel_error, 0.25, 
                       f"Quantization error too high: {mean_rel_error:.4f}")

    def test_basic_weight_quantization(self):
        """Test basic weight quantization precision"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        weight = torch.randn(256, 512, dtype=torch.float32, device=device)
        
        qt = QuantizedTensor.from_float(
            weight,
            "BlockWiseINT8Layout",
            block_size=128,
            is_weight=True
        )
        
        self.assertEqual(qt.shape, weight.shape)
        self.assertEqual(qt.dtype, torch.int8)
        
        dequantized = qt.dequantize()
        error = (dequantized - weight).abs().mean()
        self.assertLess(error, 0.1, "Mean reconstruction error too high")

    def test_large_activation_quantization(self):
        """Test activation quantization with larger tensor"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        activation = torch.randn(16, 128, 4096, dtype=torch.float32, device=device)
        
        qt = QuantizedTensor.from_float(
            activation,
            "BlockWiseINT8Layout",
            block_size=128,
            is_weight=False
        )
        
        self.assertEqual(qt.shape, activation.shape)
        self.assertEqual(qt.dtype, torch.int8)
        
        dequantized = qt.dequantize()
        error = (dequantized - activation).abs().mean()
        self.assertLess(error, 0.1, "Mean reconstruction error too high")

    def test_quantized_linear_precision(self):
        """Test quantized linear operation precision"""
        torch.manual_seed(42)
        device = torch.device('cuda' if has_gpu() else 'cpu')
        
        batch_size = 16
        seq_len = 128
        in_features = 2048
        out_features = 2048
        block_size = 128
        
        input_fp32 = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32, device=device)
        weight_fp32 = torch.randn(out_features, in_features, dtype=torch.float32, device=device)
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Quantize both
        input_q = QuantizedTensor.from_float(
            input_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=False
        )
        
        weight_q = QuantizedTensor.from_float(
            weight_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=True
        )
        
        # Compute quantized linear (returns QuantizedTensor by default)
        output_q = torch.nn.functional.linear(input_q, weight_q, bias)
        self.assertIsInstance(output_q, QuantizedTensor, "Default output should be QuantizedTensor")
        
        # Dequantize for comparison
        output_dequant = output_q.dequantize()
        
        # Compute reference
        output_ref = torch.nn.functional.linear(input_fp32, weight_fp32, bias)
        
        self.assertEqual(output_dequant.shape, output_ref.shape)
        
        mean_rel_error = ((output_dequant - output_ref).abs() / (output_ref.abs() + 1e-6)).mean()
        self.assertLess(mean_rel_error, 0.2, "Mean relative error too high")

    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_triton_vs_pytorch_precision(self):
        """Compare Triton kernel vs PyTorch fallback precision"""
        # Check if Triton is available
        try:
            from comfy.int8_kernels import int8_gemm as triton_int8_gemm
            has_triton = True
        except ImportError:
            self.skipTest("Triton kernels not available")
        
        torch.manual_seed(42)
        device = torch.device('cuda')
        
        batch_size = 4
        seq_len = 16
        in_features = 256
        out_features = 512
        block_size = 128
        
        # Create test data
        input_fp32 = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32, device=device)
        weight_fp32 = torch.randn(out_features, in_features, dtype=torch.float32, device=device)
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Quantize
        input_q = QuantizedTensor.from_float(
            input_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=False
        )
        
        weight_q = QuantizedTensor.from_float(
            weight_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=True
        )
        
        # Extract quantized data
        a_int8, a_scale, _, _ = BlockWiseINT8Layout.get_plain_tensors(input_q)
        b_int8, b_scale, _, _ = BlockWiseINT8Layout.get_plain_tensors(weight_q)
        
        # Run Triton version (via _int8_gemm_triton_or_fallback)
        output_triton = _int8_gemm_triton_or_fallback(a_int8, a_scale, b_int8, b_scale, block_size, bias)
        
        # Run PyTorch fallback directly
        output_pytorch = _int8_gemm_pytorch_fallback(a_int8, a_scale, b_int8, b_scale, block_size, bias)
        
        # Compute reference
        output_ref = torch.nn.functional.linear(input_fp32, weight_fp32, bias)
        
        # Compare errors
        error_triton = ((output_triton - output_ref).abs() / (output_ref.abs() + 1e-6)).mean()
        error_pytorch = ((output_pytorch - output_ref).abs() / (output_ref.abs() + 1e-6)).mean()
        error_between = (output_triton - output_pytorch).abs().mean()
        
        self.assertLess(error_triton, 0.2, "Triton error too high")
        self.assertLess(error_pytorch, 0.2, "PyTorch error too high")
        self.assertLess(error_between, 4e-3, "Triton and PyTorch implementations differ")
        
        # Test via high-level API (torch dispatch)
        output_dispatch = torch.nn.functional.linear(input_q, weight_q, bias)
        
        # Dequantize if needed
        if isinstance(output_dispatch, QuantizedTensor):
            output_dispatch_fp32 = output_dispatch.dequantize()
        else:
            output_dispatch_fp32 = output_dispatch
        
        # Compare with reference
        error_dispatch = ((output_dispatch_fp32 - output_ref).abs() / (output_ref.abs() + 1e-6)).mean()
        self.assertLess(error_dispatch, 0.2, "Torch dispatch error too high")
        
        # Compare dispatch output with low-level Triton output
        error_dispatch_vs_triton = (output_dispatch_fp32 - output_triton).abs().mean()
        self.assertLess(error_dispatch_vs_triton, 0.2, "Dispatch differs from low-level implementation")

    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_int8_vs_fp8_precision(self):
        """Compare INT8 vs FP8 precision"""
        # Check if FP8 is available
        try:
            test_tensor = torch.randn(16, 16, device='cuda', dtype=torch.float32)
            _ = test_tensor.to(torch.float8_e4m3fn)
        except (RuntimeError, AttributeError):
            self.skipTest("FP8 dtypes not supported on this system")
        
        torch.manual_seed(42)
        device = torch.device('cuda')
        
        batch_size = 16
        seq_len = 128
        in_features = 2048
        out_features = 2048
        block_size = 128
        
        # Create test data
        input_fp32 = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32, device=device)
        weight_fp32 = torch.randn(out_features, in_features, dtype=torch.float32, device=device)
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Quantize with INT8
        input_int8 = QuantizedTensor.from_float(
            input_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=False
        )
        
        weight_int8 = QuantizedTensor.from_float(
            weight_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=True
        )
        
        # Quantize with FP8
        input_fp8 = QuantizedTensor.from_float(
            input_fp32,
            "TensorCoreFP8Layout",
            dtype=torch.float8_e4m3fn
        )
        
        weight_fp8 = QuantizedTensor.from_float(
            weight_fp32,
            "TensorCoreFP8Layout",
            dtype=torch.float8_e4m3fn
        )
        
        # Compute outputs
        output_int8_q = torch.nn.functional.linear(input_int8, weight_int8, bias)
        output_int8 = output_int8_q.dequantize() if isinstance(output_int8_q, QuantizedTensor) else output_int8_q
        
        # FP8 doesn't support fused bias, so add it manually
        output_fp8 = torch.nn.functional.linear(input_fp8, weight_fp8, None)
        if bias is not None:
            output_fp8 = output_fp8 + bias
        if isinstance(output_fp8, QuantizedTensor):
            output_fp8 = output_fp8.dequantize()
        
        output_ref = torch.nn.functional.linear(input_fp32, weight_fp32, bias)
        
        # Compare precision
        error_int8 = ((output_int8 - output_ref).abs() / (output_ref.abs() + 1e-6)).mean()
        error_fp8 = ((output_fp8 - output_ref).abs() / (output_ref.abs() + 1e-6)).mean()
        error_between = (output_int8 - output_fp8).abs().mean()
        
        self.assertLess(error_int8, 0.15, "INT8 error too high")
        self.assertLess(error_fp8, 0.4, "FP8 error too high")
        
        # Memory usage comparison
        int8_memory = input_int8._qdata.element_size() * input_int8._qdata.numel() + \
                      weight_int8._qdata.element_size() * weight_int8._qdata.numel()
        fp8_memory = input_fp8._qdata.element_size() * input_fp8._qdata.numel() + \
                     weight_fp8._qdata.element_size() * weight_fp8._qdata.numel()
        fp32_memory = input_fp32.element_size() * input_fp32.numel() + \
                      weight_fp32.element_size() * weight_fp32.numel()
        
        self.assertLess(int8_memory, fp32_memory, "INT8 should use less memory than FP32")
        self.assertLess(fp8_memory, fp32_memory, "FP8 should use less memory than FP32")

    def test_output_types(self):
        """Test output types for all registered operations"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        torch.manual_seed(42)
        
        batch_size = 4
        seq_len = 16
        in_features = 256
        out_features = 512
        block_size = 128
        
        # Create test data
        input_fp32 = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32, device=device)
        weight_fp32 = torch.randn(out_features, in_features, dtype=torch.float32, device=device)
        bias = torch.randn(out_features, dtype=torch.float32, device=device)
        
        # Quantize with INT8
        input_int8 = QuantizedTensor.from_float(
            input_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=False
        )
        weight_int8 = QuantizedTensor.from_float(
            weight_fp32,
            "BlockWiseINT8Layout",
            block_size=block_size,
            is_weight=True
        )
        
        # Test 1: linear with quantized output (default)
        output = torch.nn.functional.linear(input_int8, weight_int8, bias)
        self.assertIsInstance(output, QuantizedTensor, "Default output should be QuantizedTensor")
        self.assertEqual(output.layout_type, "BlockWiseINT8Layout")
        
        # Test 2: linear with explicit dequantization
        output_q = torch.nn.functional.linear(input_int8, weight_int8, bias)
        output_reg = output_q.dequantize()
        self.assertNotIsInstance(output_reg, QuantizedTensor, "Dequantized output should be regular tensor")
        
        # Test 3: mm operation (2D input) - default quantized output
        input_2d = input_fp32.reshape(-1, in_features)
        input_int8_2d = QuantizedTensor.from_float(input_2d, "BlockWiseINT8Layout", block_size=block_size, is_weight=False)
        weight_int8_t = weight_int8.t()
        
        output_mm = torch.mm(input_int8_2d, weight_int8_t)
        self.assertIsInstance(output_mm, QuantizedTensor, "Default mm output should be QuantizedTensor")
        self.assertEqual(output_mm.layout_type, "BlockWiseINT8Layout")
        
        # Test 4: addmm operation - default quantized output
        output_addmm = torch.addmm(bias, input_int8_2d, weight_int8_t)
        self.assertIsInstance(output_addmm, QuantizedTensor, "Default addmm output should be QuantizedTensor")
        self.assertEqual(output_addmm.layout_type, "BlockWiseINT8Layout")
        
        # Test 5: view operation preserves quantization
        view_result = input_int8.view(batch_size * seq_len, in_features)
        self.assertIsInstance(view_result, QuantizedTensor, "view should preserve QuantizedTensor")
        self.assertEqual(view_result.layout_type, "BlockWiseINT8Layout")
        
        # Test 6: transpose operation preserves quantization
        transpose_result = weight_int8.t()
        self.assertIsInstance(transpose_result, QuantizedTensor, "transpose should preserve QuantizedTensor")
        self.assertEqual(transpose_result.layout_type, "BlockWiseINT8Layout")
        
        # Test 7: clone operation preserves quantization
        clone_result = input_int8.clone()
        self.assertIsInstance(clone_result, QuantizedTensor, "clone should preserve QuantizedTensor")
        self.assertEqual(clone_result.layout_type, "BlockWiseINT8Layout")
        
        # Test 8: detach operation preserves quantization
        detach_result = input_int8.detach()
        self.assertIsInstance(detach_result, QuantizedTensor, "detach should preserve QuantizedTensor")
        self.assertEqual(detach_result.layout_type, "BlockWiseINT8Layout")


class TestBlockWiseINT8GELU(unittest.TestCase):
    """Test INT8 block-wise GELU activation"""

    def test_int8_gelu_basic(self):
        """Test basic GELU operation with INT8 quantized tensors"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        
        batch_size = 2
        seq_len = 512
        hidden_dim = 2048
        block_size = 128
        
        # Create random input tensor
        x = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.float16, device=device)
        
        # Compute reference output (full precision)
        with torch.no_grad():
            reference_output = torch.nn.functional.gelu(x)
        
        # Quantize input
        x_quant = QuantizedTensor.from_float(x, "BlockWiseINT8Layout", block_size=block_size, is_weight=False)
        
        # Apply GELU (should use fused kernel)
        with torch.no_grad():
            output_quant = torch.nn.functional.gelu(x_quant)
        
        if isinstance(output_quant, QuantizedTensor):
            output_fp = output_quant.dequantize()
        else:
            output_fp = output_quant
        
        self.assertEqual(output_fp.shape, reference_output.shape)
        
        # Compute error metrics
        relative_error = (torch.norm(output_fp - reference_output) / torch.norm(reference_output)).item()
        self.assertLess(relative_error, 0.1, f"Relative error too high: {relative_error}")

    def test_int8_gelu_2d(self):
        """Test GELU with 2D tensors"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        
        M, N = 256, 2048
        block_size = 128
        
        x = torch.randn(M, N, dtype=torch.float16, device=device)
        reference_output = torch.nn.functional.gelu(x)
        
        # Quantize and apply GELU
        x_quant = QuantizedTensor.from_float(x, "BlockWiseINT8Layout", block_size=block_size, is_weight=False)
        
        with torch.no_grad():
            output_quant = torch.nn.functional.gelu(x_quant)
        
        if isinstance(output_quant, QuantizedTensor):
            output_fp = output_quant.dequantize()
        else:
            output_fp = output_quant
        
        relative_error = (torch.norm(output_fp - reference_output) / torch.norm(reference_output)).item()
        self.assertLess(relative_error, 0.1, f"Relative error too high: {relative_error}")

    def test_int8_gelu_different_shapes(self):
        """Test GELU with various tensor shapes"""
        device = torch.device('cuda' if has_gpu() else 'cpu')
        block_size = 128
        
        test_shapes = [
            (128, 1024),        # 2D
            (4, 512, 2048),     # 3D
            (2, 8, 128, 1024),  # 4D
        ]
        
        for shape in test_shapes:
            with self.subTest(shape=shape):
                x = torch.randn(*shape, dtype=torch.float16, device=device)
                reference_output = torch.nn.functional.gelu(x)
                
                # Quantize and apply GELU
                x_quant = QuantizedTensor.from_float(x, "BlockWiseINT8Layout", block_size=block_size, is_weight=False)
                
                with torch.no_grad():
                    output_quant = torch.nn.functional.gelu(x_quant)
                
                if isinstance(output_quant, QuantizedTensor):
                    output_fp = output_quant.dequantize()
                else:
                    output_fp = output_quant
                
                relative_error = (torch.norm(output_fp - reference_output) / torch.norm(reference_output)).item()
                self.assertLess(relative_error, 0.1, f"Relative error too high for shape {shape}: {relative_error}")


class TestBlockWiseINT8QuantFusion(unittest.TestCase):
    """Test fused INT8 matmul + quantization kernels"""

    @unittest.skip("out_quant parameter not yet implemented in torch ops")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_int8_linear_with_out_quant(self):
        """Test INT8 linear operation with fused output quantization"""
        batch_size = 4
        seq_len = 256
        input_dim = 1024
        output_dim = 2048
        block_size = 128
        
        # Create input tensor
        input_fp = torch.randn(batch_size, seq_len, input_dim, dtype=torch.float16, device='cuda')
        weight_fp = torch.randn(output_dim, input_dim, dtype=torch.float16, device='cuda')
        bias = torch.randn(output_dim, dtype=torch.float16, device='cuda')
        
        # Quantize input and weight
        input_q = QuantizedTensor.from_float(
            input_fp, 
            "BlockWiseINT8Layout", 
            block_size=block_size, 
            is_weight=False
        )
        
        weight_q = QuantizedTensor.from_float(
            weight_fp, 
            "BlockWiseINT8Layout", 
            block_size=block_size, 
            is_weight=True
        )
        
        # Test 1: Regular linear (float output)
        output_float = torch.ops.aten.linear.default(input_q, weight_q, bias)
        self.assertIsNotNone(output_float)
        self.assertEqual(output_float.shape, (batch_size, seq_len, output_dim))
        
        # Test 2: Linear with fused output quantization (out_quant=True)
        output_quant = torch.ops.aten.linear.default(
            input_q, weight_q, bias
        )
        
        self.assertIsInstance(output_quant, QuantizedTensor, "Output should be QuantizedTensor when out_quant=True")
        self.assertEqual(output_quant._layout_type, "BlockWiseINT8Layout")
        
        # Verify scale shape matches activation format
        expected_scale_shape = (batch_size, seq_len, output_dim // block_size)
        actual_scale_shape = output_quant._layout_params['scale'].shape
        self.assertEqual(actual_scale_shape, expected_scale_shape, "Scale shape should match activation format")
        
        # Dequantize and compare
        output_dequant = output_quant.dequantize()
        self.assertEqual(output_dequant.shape, (batch_size, seq_len, output_dim))
        
        # Compare with float output
        diff = (output_float - output_dequant).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        relative_error = (diff / (output_float.abs() + 1e-6)).mean().item()
        
        self.assertLess(relative_error, 0.15, f"Relative error too high: {relative_error}")

    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_int8_addmm_with_out_quant(self):
        """Test INT8 addmm operation with fused output quantization"""
        M, K, N = 512, 1024, 2048
        block_size = 128
        
        # Create tensors
        input_fp = torch.randn(M, K, dtype=torch.float16, device='cuda')
        weight_fp = torch.randn(N, K, dtype=torch.float16, device='cuda')
        bias = torch.randn(N, dtype=torch.float16, device='cuda')
        
        # Quantize
        input_q = QuantizedTensor.from_float(
            input_fp, "BlockWiseINT8Layout", 
            block_size=block_size, is_weight=False
        )
        weight_q = QuantizedTensor.from_float(
            weight_fp, "BlockWiseINT8Layout", 
            block_size=block_size, is_weight=True
        )
        
        # Test with out_quant=True
        output_quant = torch.ops.aten.addmm.default(
            bias, input_q, weight_q.t()
        )
        
        self.assertIsInstance(output_quant, QuantizedTensor, "Output should be QuantizedTensor when out_quant=True")
        self.assertEqual(output_quant.shape, (M, N))
        self.assertEqual(output_quant._layout_type, "BlockWiseINT8Layout")
        
        # Verify it can be dequantized
        output_dequant = output_quant.dequantize()
        self.assertEqual(output_dequant.shape, (M, N))
        self.assertEqual(output_dequant.dtype, torch.float16)


# Benchmark tests (skipped by default)
class TestBlockWiseINT8Benchmarks(unittest.TestCase):
    """Performance benchmark tests for BlockWiseINT8Layout"""

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_runtime_comparison(self):
        """Benchmark INT8 quantized ops via torch dispatch"""
        # This is a placeholder for the comprehensive runtime comparison
        # See test_int8_blockwise.py::test_runtime_comparison for full implementation
        self.skipTest("Benchmark test - run separately")

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_int8_vs_fp8_runtime(self):
        """Benchmark INT8 vs FP8 runtime"""
        # See test_int8_blockwise.py::test_int8_vs_fp8_runtime for full implementation
        self.skipTest("Benchmark test - run separately")

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_quantization_dequantization_runtime(self):
        """Benchmark quantization and dequantization operations"""
        # See test_int8_blockwise.py::test_quantization_dequantization_runtime for full implementation
        self.skipTest("Benchmark test - run separately")

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_fp16_vs_int8_real_model_sizes(self):
        """Compare FP16 vs INT8 vs FP8 on actual model sizes"""
        # See test_int8_blockwise.py::test_fp16_vs_int8_real_model_sizes for full implementation
        self.skipTest("Benchmark test - run separately")

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_systematic_benchmark(self):
        """Comprehensive systematic benchmark across multiple dimensions"""
        # See test_int8_blockwise.py::test_systematic_benchmark for full implementation
        self.skipTest("Benchmark test - run separately")

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_gelu_benchmark(self):
        """Benchmark INT8 GELU vs FP16 GELU"""
        # See test_int8_gelu.py::benchmark_int8_gelu for full implementation
        self.skipTest("Benchmark test - run separately")

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_gelu_systematic_benchmark(self):
        """Systematic GELU benchmark across different dimensions"""
        # See test_int8_gelu.py::benchmark_int8_gelu_systematic for full implementation
        self.skipTest("Benchmark test - run separately")

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_gelu_real_model_sizes(self):
        """Test FP16 vs INT8 GELU on actual model sizes"""
        # See test_int8_gelu.py::test_fp16_vs_int8_real_model_sizes for full implementation
        self.skipTest("Benchmark test - run separately")

    @unittest.skip("perf benchmark only")
    @unittest.skipUnless(has_gpu(), "GPU not available")
    def test_quant_fusion_performance(self):
        """Compare performance of fused vs separate quantization"""
        # See test_int8_quant_fusion.py::test_performance_comparison for full implementation
        self.skipTest("Benchmark test - run separately")


if __name__ == "__main__":
    unittest.main()
