import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import MODELS, L, onehot, set_seed


class CNN(nn.Module):
    def __init__(self, length=L, n_filters=64, k1=15, pool=4, k2=7, hidden=32):
        super().__init__()
        self.conv1 = nn.Conv1d(4, n_filters, k1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(pool)
        self.conv2 = nn.Conv1d(n_filters, n_filters, k2)
        self.relu2 = nn.ReLU()
        l2 = (length - k1 + 1) // pool - k2 + 1
        self.gpool = nn.MaxPool1d(l2)
        self.fc1 = nn.Linear(n_filters, hidden)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.gpool(self.relu2(self.conv2(x))).flatten(1)
        return self.fc2(self.relu3(self.fc1(x)))


class ProbModel(nn.Module):
    def __init__(self, cnn):
        super().__init__()
        self.cnn = cnn
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.cnn(x))


@torch.no_grad()
def predict(net, seqs, batch=2048):
    net.eval()
    out = []
    for i in range(0, len(seqs), batch):
        x = torch.from_numpy(onehot(seqs[i:i + batch]))
        out.append(torch.sigmoid(net(x)).squeeze(1).numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train(train_data, val_data, seed, epochs=30, batch=128, lr=1e-3,
          weight_decay=1e-4, patience=5, verbose=True):
    set_seed(seed)
    Xtr, ytr = torch.from_numpy(onehot(train_data[0])), torch.from_numpy(train_data[1]).float()
    net = CNN()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    history = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(ytr), generator=g)
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(net(Xtr[idx]).squeeze(1), ytr[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        val_auc = roc_auc_score(val_data[1], predict(net, val_data[0]))
        history.append({"epoch": ep + 1, "train_loss": total / len(ytr), "val_auroc": val_auc})
        if verbose:
            print(f"  epoch {ep + 1:2d}  loss {total / len(ytr):.4f}  val AUROC {val_auc:.4f}")
        if val_auc > best + 1e-4:
            best, bad = val_auc, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"best_val_auroc": best, "seconds": time.time() - t0, "history": history}


def evaluate(net, data):
    p = predict(net, data[0])
    return {"auroc": float(roc_auc_score(data[1], p)),
            "auprc": float(average_precision_score(data[1], p))}


def save_model(net, name):
    torch.save(net.state_dict(), os.path.join(MODELS, f"{name}.pt"))


def load_model(name):
    net = CNN()
    net.load_state_dict(torch.load(os.path.join(MODELS, f"{name}.pt"), weights_only=True))
    net.eval()
    return net
