"""Train an E5 query adapter and its information-matched controls on train only."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORK = Path(os.getenv("QILIN_ROOT") or Path(__file__).resolve().parents[5]) / "work/qilin_study"
CACHE = WORK / "intents"
MODES = ("query", "own", "shown", "positive")
SEEDS = (42, 17, 91)
EPOCHS, BATCH, LR = 5, 256, 0.001
WIDTH, TEMPERATURE = 32, 0.03


class Adapter(nn.Module):
    """Learn a direction plus two gates for personal and collective evidence."""
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("centers", torch.zeros(3, dim))
        self.net = nn.Sequential(nn.Linear(3 * dim, WIDTH), nn.LayerNorm(WIDTH),
                                 nn.SiLU(), nn.Dropout(.15), nn.Linear(WIDTH, dim + 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # A nuisance term absorbs some ranking bias during training only.
        self.position = nn.Parameter(-torch.log1p(torch.arange(31).float()))

    def center_inputs(self, *channels):
        for center, x in zip(self.centers, channels):
            present = (x != 0).any(dim=1)
            center.copy_(x.sum(0) / present.sum().clamp_min(1))

    def forward(self, q, own, peer, return_gates=False):
        scale = q.size(1) ** 0.5
        channels = torch.stack([q, own, peer], dim=1)
        present = channels.ne(0).any(dim=2, keepdim=True)
        centered = F.normalize((channels - self.centers) * present, dim=2)
        raw = self.net(centered.flatten(1) * scale)
        gates = raw[:, -2:].tanh() * present[:, 1:, 0]
        history = (gates[:, :, None] * centered[:, 1:]).sum(1)
        direction = raw[:, :-2] / scale + history
        adapted = F.normalize(q + 0.25 * direction, dim=1)
        return (adapted, gates) if return_gates else adapted


def load(side):
    with np.load(CACHE / f"{side}.npz") as f:
        keys = ["q", "own", "positive", "shown", "ids", "starts", "position"]
        if side == "train":
            keys.extend(["like", "strong"])
        data = {k: torch.from_numpy(f[k]) for k in keys}
    folder = WORK / "holdout" if side == "test" else WORK
    titles = np.load(folder / "semantic/titles.npy", mmap_mode="r")
    ids = data["ids"].numpy()
    items = torch.from_numpy(titles[ids.clip(min=0)]).float()
    items[ids < 0] = 0
    data["items"] = F.normalize(items, dim=1)
    data["size"] = torch.diff(data["starts"], append=torch.tensor([len(ids)]))
    return data


def inputs(data, mode):
    q = data["q"]
    zero = torch.zeros_like(q)
    own = zero if mode == "query" else data["own"]
    peer = data[mode] if mode in ("positive", "shown") else zero
    return q, own, peer


def fit(train, mode, seed):
    torch.manual_seed(seed)
    q, own, peer = inputs(train, mode)
    model = Adapter(q.shape[1])
    model.center_inputs(q, own, peer)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    labels = train["strong"].float() + 2 * train["like"].float()
    starts, size = train["starts"], train["size"]
    rows = starts[:, None] + torch.arange(size.max())
    valid = rows < (starts + size)[:, None]
    rows[~valid] = 0
    valid &= train["ids"][rows] >= 0
    gain = labels[rows] * valid
    # A query without gain has zero listwise loss, but stays in the evaluation.
    eligible = torch.where((gain.sum(1) > 0) & (valid.sum(1) > 1))[0]
    target = gain / gain.sum(1, keepdim=True).clamp_min(1)
    losses = []
    for _ in range(EPOCHS):
        total = 0.
        for ix in eligible[torch.randperm(len(eligible))].split(BATCH):
            idx = rows[ix]
            query = model(q[ix], own[ix], peer[ix])
            cosine = torch.bmm(train["items"][idx], query.unsqueeze(2)).squeeze(2)
            logit = cosine / TEMPERATURE + model.position[train["position"][idx]]
            logprob = logit.masked_fill(~valid[ix], -1e6).log_softmax(1)
            loss = -(logprob * target[ix]).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ix)
        losses.append(total / len(eligible))
    return model.eval(), dict(seed=seed, mode=mode, queries=len(eligible), loss=losses)


@torch.no_grad()
def score(model, data, mode):
    q, gates = model(*inputs(data, mode), return_gates=True)
    scores = (q.repeat_interleave(data["size"], dim=0) * data["items"]).sum(1)
    return scores.numpy(), gates.numpy()


def train_all(folder):
    train = load("train")
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for seed in SEEDS:
        for mode in MODES:
            model, row = fit(train, mode, seed)
            torch.save(model.state_dict(), folder / f"{mode}_{seed}.pt")
            records.append(row)
            print(seed, mode, row["queries"], np.round(row["loss"], 4), flush=True)
    config = dict(seeds=SEEDS, epochs=EPOCHS, batch=BATCH, learning_rate=LR,
                  temperature=TEMPERATURE, width=WIDTH, torch=torch.__version__, training=records)
    (folder / "training.json").write_text(json.dumps(config, indent=2) + "\n")


def predict(side, folder):
    data = load(side)
    scores, gates = {}, []
    for mode in MODES:
        per_seed = []
        for seed in SEEDS:
            model = Adapter(data["q"].shape[1])
            model.load_state_dict(torch.load(folder / f"{mode}_{seed}.pt", weights_only=True))
            prediction, weights = score(model.eval(), data, mode)
            per_seed.append(prediction)
            if mode == "positive":
                gates.append(weights)
                # Same fitted model, suppress the peer channel only at inference.
                scores.setdefault("masked", []).append(score(model, data, "own")[0])
        scores[mode] = np.stack(per_seed)
    np.savez(CACHE / f"net_{side}.npz", **scores, gates=gates)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["train", "val", "test"])
    cli.add_argument("--models", type=Path, required=True)
    args = cli.parse_args()
    if args.step == "train":
        train_all(args.models)
    else:
        predict(args.step, args.models)
