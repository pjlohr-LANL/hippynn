"""Check the accelerator and record portable metadata before timing HIPPYNN."""
import json
import os
import sys
from pathlib import Path


def identify(torch):
    cuda = torch.cuda
    if not cuda.is_available():
        raise RuntimeError("PyTorch cannot see a CUDA or ROCm device")
    name = cuda.get_device_name(0)
    props = cuda.get_device_properties(0)
    if torch.version.hip:
        arch = props.gcnArchName.split(":")[0]
        if arch != "gfx90a":
            raise RuntimeError(f"Expected gfx90a on ROCm, got {name} ({arch})")
        # Several GPUs share gfx90a. Confirm the MI250X allocation separately.
        target = "mi250x"
    else:
        major, minor = cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        if "A100" not in name.upper() or arch != "sm_80" or "MIG" in name.upper():
            raise RuntimeError(f"Expected a full A100 on CUDA, got {name} ({arch})")
        target = "a100"
    expected = os.environ.get("BENCHMARK_GPU", target).lower()
    if expected != target:
        raise RuntimeError(f"Requested {expected}, detected {target}")
    return dict(target=target, name=name, architecture=arch, memory_bytes=props.total_memory,
                multiprocessors=props.multi_processor_count, visible_devices=cuda.device_count())


def main(output):
    import torch
    import triton
    import hippynn
    from hippynn import custom_kernels as ck
    from hippynn.custom_kernels.registry import PremixKernels

    if not Path(hippynn.__file__).resolve().is_relative_to(Path.cwd()):
        raise RuntimeError("HIPPYNN was imported from outside the prepared tree")
    info = identify(torch)
    info.update(pytorch=torch.__version__, triton=triton.__version__, rocm=torch.version.hip,
                cuda=torch.version.cuda, matmul_precision=torch.get_float32_matmul_precision())
    if info["matmul_precision"] != "highest":
        raise RuntimeError("Expected full FP32 matmul precision")
    if ck.set_custom_kernels("auto") != "triton":
        raise RuntimeError("Triton is unavailable")
    if not {"triton", "triton_tiled"} <= set(PremixKernels.get_available_implementations()):
        raise RuntimeError("Both Triton premix implementations are required")
    if ck.mixmsg is not PremixKernels.get_implementation("triton").mixmsg:
        raise RuntimeError("Automatic dispatch did not select Triton premix")
    print(json.dumps(info, indent=2))
    output.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
