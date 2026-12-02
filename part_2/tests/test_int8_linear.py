import pytest
import torch

from engines import Int8Linear


@pytest.mark.parametrize("n_out", [96, 100])          # 100 is not a multiple of 32 -> padded rows, sliced output
def test_int8_linear_close_to_fp32(n_out):
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, n_out, bias=True)
    q = Int8Linear(lin, "cpu", torch.float32, chunk=40)   # chunk < rows exercises the chunked path
    x = torch.randn(3, 7, 256)
    ref, out = lin(x), q(x)
    assert out.shape == ref.shape
    rel = (out - ref).abs().max() / ref.abs().max()
    assert rel < 0.02, float(rel)
