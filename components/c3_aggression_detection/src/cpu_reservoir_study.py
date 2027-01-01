"""Offline comparison on the existing weak-label research split."""
import argparse
from pathlib import Path

import torch
from torch import nn

from src.cpu_sequence_benchmark import guard, compare, raw


class Reservoir(nn.Module):
    def __init__(self, width, size=96):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, width, 1))
        self.register_buffer("scale", torch.ones(1, width, 1))
        self.register_buffer("projection", torch.randn(width, size) / width**0.5)
        self.register_buffer("rotation", torch.linalg.qr(torch.randn(size, size)).Q * .85)
        self.register_buffer("bias", torch.randn(size) * .35)
        self.readout = nn.Linear(size * 2, 1)

    def forward(self, x):
        inputs = torch.asinh((x - self.mean) / self.scale).transpose(1, 2) @ self.projection
        state = torch.zeros_like(inputs[:, 0])
        history = []
        for step in inputs.unbind(1):
            state = torch.tanh(step + self.bias + state @ self.rotation)
            history.append(state)
        return self.readout(torch.cat([state, torch.stack(history).mean(0)], 1)).flatten()


def run(out):
    plan_file = raw.ROOT / "plan.json"
    plan = raw.read(plan_file)
    guard(plan)
    out.mkdir(parents=True, exist_ok=False)
    train = raw.load(plan["rows"], "fit")
    dev = raw.load(plan["rows"], "dev")
    seeds = [103, 211, 307]
    models = []
    for seed in seeds:
        model, counts = raw.fit(train, seed, factory=Reservoir)
        models.append(model)
        print("CPU fit complete", seed, counts, flush=True)
    choice, grid = raw.select(dev, raw.predict(models, dev), max_alarms=1)
    raw.write_json(out / "development.json", dict(
        choice=choice, grid=grid, seeds=seeds, counts=counts,
        plan=raw.sha256(plan_file), fit_sources=len(train[0]), dev_sources=len(dev[0]),
        weak_labels=True, torch_version=str(torch.__version__)))
    with (out / "research.pt").open("xb") as f:
        torch.save(dict(states=[m.state_dict() for m in models], weak_labels=True,
                        family="reservoir", level=choice["level"]), f)
    print("Development", choice, flush=True)
    data = raw.load(plan["rows"], "eval")
    stats, events = raw.evaluate(data, raw.predict(models, data), choice["level"])
    for event in events:
        event["proxy_time_s"] = event.pop("contact_s")
    summary = compare(events)
    summary["reservoir"] = stats
    raw.write_json(out / "comparison.json", dict(
        summary=summary, records=events, archived_references=True,
        verified_contact=False, locked_test_used=False))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=raw.ROOT / "reservoir_v1")
    torch.set_num_threads(2)
    run(parser.parse_args().out)
