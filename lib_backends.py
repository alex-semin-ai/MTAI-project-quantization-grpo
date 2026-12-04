"""Fake quantization through libraries. Each function takes a weight matrix x [C, K] (float32, C output channels, K input dimension) and returns the dequantized
matrix, a float32 tensor of the same shape that holds only values of the low-bit grid.

Backends (the name goes into QConfig.backend)
  torchao    torchao.quantization.qat.IntxFakeQuantizer, symmetric, 2 to 8 bits, one scale per row (group 0) or per group of `group` columns of a row.
             The library needs a row length that the group divides, so the row is padded with zeros to a multiple of the group (a zero never raises the absolute maximum,
             so no scale changes) and cut back afterwards. The same rule as the own code in quant_sampler.py.
             The signed grid of b bits is [-2^(b-1), 2^(b-1) - 1], so the positive side has one level less than the negative side. For 2 bits the levels are -2, -1, 0, 1 and
             the grid is clearly lopsided, the largest positive weight of a group is clipped by about a third of its size. This is a property of the library, the own code uses a grid
             that is symmetric around zero (-qmax to qmax), so the two backends are not the same noise at 2 and 3 bits.
  modelopt   NVIDIA Model Optimizer (nvidia-modelopt), modelopt.torch.quantization.quantize on a temporary Linear. spec "int8" (INT8_WEIGHT_ONLY_CFG, per channel),
             "int4_b<N>" (INT4_BLOCKWISE_WEIGHT_ONLY_CFG with block size N), "fp8_2d" (FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG). The FP4 formats of the library need a CUDA device.
  torch      Plain PyTorch. spec "int8_pc" (torch.fake_quantize_per_channel_affine) and "fp8_e4m3_pc", "fp8_e5m2_pc" (the float8 dtypes, one scale per row).
The libraries are imported when first used, so this file imports without them. A missing library raises ImportError with the name of the package.

Self test  python tests/test_lib_backends.py
"""
import contextlib
import copy
import io

import torch
import torch.nn.functional as F

_CACHE = {}

FP8_MAX = {"fp8_e4m3_pc": (torch.float8_e4m3fn, 448.0), "fp8_e5m2_pc": (torch.float8_e5m2, 57344.0)}


# ------------------------------------------------------------------------------------------------------ torchao
def _torchao_quantizer(bits, group):
    key = ("torchao", bits, group)
    if key not in _CACHE:
        try:
            from torchao.quantization.qat import IntxFakeQuantizeConfig, IntxFakeQuantizer
            from torchao.quantization.granularity import PerAxis
        except ImportError as e:
            raise ImportError("backend torchao needs the package torchao (pip install torchao). " + str(e)) from e
        dtype = getattr(torch, f"int{bits}", None)
        if dtype is None or not 2 <= bits <= 8:
            raise ValueError(f"torchao backend supports 2 to 8 bits, got {bits}")
        if group <= 0:
            cfg = IntxFakeQuantizeConfig(dtype, granularity=PerAxis(0), is_symmetric=True)
        else:
            cfg = IntxFakeQuantizeConfig(dtype, group_size=int(group), is_symmetric=True)
        _CACHE[key] = IntxFakeQuantizer(cfg)
    return _CACHE[key]


def torchao_fake_quant(x, bits, group):
    C, K = x.shape
    fq = _torchao_quantizer(int(bits), int(group))
    if group <= 0:
        with torch.no_grad():
            return fq(x).float()
    G = -(-K // group)
    xp = F.pad(x, (0, G * group - K))
    with torch.no_grad():
        return fq(xp)[:, :K].float()


# ------------------------------------------------------------------------------------------------------ Model Optimizer
def _modelopt_module():
    if "modelopt" not in _CACHE:
        try:
            import modelopt.torch.quantization as mtq
        except ImportError as e:
            raise ImportError("backend modelopt needs the package nvidia-modelopt (pip install nvidia-modelopt). " + str(e)) from e
        _CACHE["modelopt"] = mtq
    return _CACHE["modelopt"]


def _modelopt_config(spec):
    mtq = _modelopt_module()
    if spec == "int8":
        return copy.deepcopy(mtq.INT8_WEIGHT_ONLY_CFG)
    if spec == "fp8_2d":
        return copy.deepcopy(mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG)
    if spec.startswith("int4_b"):
        block = int(spec[len("int4_b"):])
        cfg = copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
        done = False
        for e in cfg["quant_cfg"]:
            c = e.get("cfg") if isinstance(e, dict) else None
            if e.get("quantizer_name") == "*weight_quantizer" and isinstance(c, dict) and "block_sizes" in c:
                c["block_sizes"][-1] = block
                done = True
        if not done:
            raise RuntimeError("the INT4_BLOCKWISE_WEIGHT_ONLY_CFG of this nvidia-modelopt version has no weight quantizer with block_sizes, check the version")
        return cfg
    raise ValueError(f"unknown modelopt spec {spec!r}, use int8, int4_b<N> or fp8_2d")


def modelopt_fake_quant(x, spec):
    mtq = _modelopt_module()
    C, K = x.shape
    lin = torch.nn.Linear(K, C, bias=False, device=x.device)         # on the device of the weights, the library runs there
    with torch.no_grad():
        lin.weight.copy_(x)
    model = torch.nn.Sequential(lin)
    with contextlib.redirect_stdout(io.StringIO()):                  # the library prints "Inserted n quantizers" at every call
        model = mtq.quantize(model, _modelopt_config(spec), forward_loop=None)
    with torch.no_grad():
        return model[0].weight_quantizer(model[0].weight).float().detach().clone()


# ------------------------------------------------------------------------------------------------------ plain torch
def torch_fake_quant(x, spec):
    if spec == "int8_pc":
        amax = x.abs().amax(dim=1).clamp_min(1e-12)
        scale = amax / 127.0
        zp = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
        return torch.fake_quantize_per_channel_affine(x, scale.float(), zp, 0, -127, 127)
    if spec in FP8_MAX:
        dtype, fmax = FP8_MAX[spec]
        scale = (x.abs().amax(dim=1, keepdim=True) / fmax).clamp_min(1e-12)
        return (x / scale).to(dtype).to(torch.float32) * scale
    raise ValueError(f"unknown torch spec {spec!r}, use int8_pc, fp8_e4m3_pc or fp8_e5m2_pc")


# ------------------------------------------------------------------------------------------------------ one entry
def fake_quant(x, backend, bits=8, group=0, spec=""):
    """Dispatch. x is [C, K] float32."""
    if backend == "torchao":
        return torchao_fake_quant(x, bits, group)
    if backend == "modelopt":
        return modelopt_fake_quant(x, spec)
    if backend == "torch":
        return torch_fake_quant(x, spec)
    raise ValueError(f"unknown backend {backend!r}")


def backend_versions():
    """The versions of the libraries that are installed, for the logs."""
    out = {"torch": torch.__version__}
    for name, mod in (("torchao", "torchao"), ("modelopt", "modelopt")):
        try:
            out[name] = __import__(mod).__version__
        except Exception:
            out[name] = None
    return out
