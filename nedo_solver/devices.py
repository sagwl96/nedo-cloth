"""Which solver devices work on this machine: python -m nedo_solver.devices -> one JSON line {device: [ok, detail]}."""
import json


def probe():
    found = {}
    try:
        import warp as wp
        wp.config.quiet = True
        wp.init()
        if wp.is_cuda_available():
            found["cuda"] = [True, wp.get_device("cuda:0").name]
        else:
            found["cuda"] = [False, "no NVIDIA GPU or driver"]
    except Exception as err:  # wheel missing (macOS) or a broken driver
        found["cuda"] = [False, f"{type(err).__name__}: {err}"[:120]]
    try:
        import wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        found["webgpu"] = [adapter is not None, f"{adapter.info['backend_type']} {adapter.info['device']}"
                           if adapter is not None else "no GPU adapter"]
    except Exception as err:
        found["webgpu"] = [False, f"{type(err).__name__}: {err}"[:120]]
    found["cpu"] = [True, "NumPy"]
    return found


if __name__ == "__main__":
    print(json.dumps(probe()))
