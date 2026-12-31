"""Probe Ray's per-actor Ascend device assignment without loading a model."""
import os
import sys


class _Probe:
    def inspect_binding(self):
        import ray

        ids = ray.get_runtime_context().get_accelerator_ids().get("NPU", [])
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
        preimport = "torch_npu" in sys.modules
        import torch
        import torch_npu  # noqa: F401

        count = torch.npu.device_count()
        logic = acl_ret = None
        try:
            import acl
        except ImportError:
            acl = None
        lookup = getattr(getattr(acl, "rt", None), "get_logic_dev_id_by_user_dev_id", None)
        if lookup is not None:
            logic, acl_ret = lookup(0)
        return dict(pid=os.getpid(), ids=ids, visible=visible, preimport=preimport,
                    count=count, logic=logic, acl_ret=acl_ret)

    def test_tensor(self):
        import torch

        torch.npu.set_device(0)
        x = torch.ones(1024).to("npu:0")
        torch.npu.synchronize()
        return x[0].item() == 1


def validate_bindings(rows, devices):
    """Ray IDs and the ACL logical IDs for user device 0 must agree."""
    for row in rows:
        print(f"Ray NPU: {row}", flush=True)
    if any(row["preimport"] for row in rows):
        print("Warning: torch_npu was already imported before the binding probe.", flush=True)
    seen = set()
    for row in rows:
        ids, visible = row["ids"], row["visible"]
        if len(ids) != 1 or visible != str(ids[0]) or row["count"] != 1:
            raise RuntimeError(f"Expected one visible NPU matching the Ray assignment: {row}")
        if row["acl_ret"] != 0 or row["logic"] is None:
            raise RuntimeError(f"Cannot verify ACL mapping via get_logic_dev_id_by_user_dev_id(0): {row}")
        if str(row["logic"]) != visible:
            raise RuntimeError(f"ACL logical ID differs from Ray assignment: {row}")
        if visible in seen:
            raise RuntimeError(f"Multiple Ray actors assigned NPU {visible}")
        seen.add(visible)
    if len(seen) != devices:
        raise RuntimeError(f"Expected {devices} distinct NPUs, got {len(seen)}")


def check_binding(devices: int) -> None:
    import ray

    if devices < 1:
        raise ValueError("devices must be positive")
    if ray.is_initialized():
        raise RuntimeError("Run the binding check in a fresh Python process")
    try:
        ray.init(address="local", include_dashboard=False, num_cpus=devices,
                 object_store_memory=256 * 1024**2, log_to_driver=False,
                 runtime_env={"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"]}})
        available = ray.cluster_resources().get("NPU", 0)
        if available < devices:
            raise RuntimeError(f"Ray detected {available} NPUs, need {devices}")
        probe = ray.remote(num_cpus=0, resources={"NPU": 1})(_Probe)
        actors = [probe.remote() for _ in range(devices)]
        rows = ray.get([a.inspect_binding.remote() for a in actors], timeout=180)
        validate_bindings(rows, devices)
        # Keep every actor alive and only touch device memory once all IDs agree.
        results = ray.get([a.test_tensor.remote() for a in actors], timeout=180)
        if not all(results):
            raise RuntimeError(f"NPU tensor check failed: {results}")
        print(f"Ray NPU binding and tensor checks passed: {devices}/{devices}")
    finally:
        ray.shutdown()
