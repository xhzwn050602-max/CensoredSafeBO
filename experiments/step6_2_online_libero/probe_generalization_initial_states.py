from online_libero_runner import FRICTION, ROOT, reset, simulator

with simulator(ROOT / "generalization_reset_probe.log") as rpc:
    print("Shared-worker 4,0 first", reset(rpc, 4, 0, FRICTION)["hash"], flush=True)
    print("Shared-worker 4,0 repeat", reset(rpc, 4, 0, FRICTION)["hash"], flush=True)
for task, state in ((4, 0), (4, 1), (5, 0), (5, 1)):
    hashes = []
    for _ in range(2):
        with simulator(ROOT / "generalization_reset_probe.log") as rpc:
            hashes.append(reset(rpc, task, state, FRICTION)["hash"])
    print(task, state, hashes, flush=True)
    if len(set(hashes)) != 1:
        raise RuntimeError(f"Fresh simulator mismatch for {(task, state)}")
