import copy
import time
import numpy as np
import torch

def train_one_epoch(net, head, loader, optimizer, loss_fn, device):
    net.train()
    head.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        feat = net(xb)
        pred = head(feat)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * xb.size(0)
        n += xb.size(0)
    return total / max(n, 1)

@torch.no_grad()
def evaluate_loss(net, head, loader, loss_fn, device):
    net.eval()
    head.eval()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        feat = net(xb)
        pred = head(feat)
        loss = loss_fn(pred, yb)
        total += loss.item() * xb.size(0)
        n += xb.size(0)
    return total / max(n, 1)

def fit_with_early_stopping(net, head, train_loader, val_loader, optimizer, loss_fn,
                            device, epochs=50, patience=5):
    best_loss = np.inf
    best_net = copy.deepcopy(net.state_dict())
    best_head = copy.deepcopy(head.state_dict())
    wait = 0
    t0 = time.time()
    epoch = 0

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        tr = train_one_epoch(net, head, train_loader, optimizer, loss_fn, device)
        va = evaluate_loss(net, head, val_loader, loss_fn, device) if val_loader else tr
        elapsed = time.time() - t0
        eta = elapsed / epoch * (epochs - epoch)
        print(f"[epoch {epoch}/{epochs}] train={tr:.4f} val={va:.4f} "
              f"epoch_s={time.time() - t_ep:.0f} elapsed={elapsed / 60:.1f}m eta={eta / 60:.1f}m "
              f"best={best_loss:.4f} wait={wait}")

        if va < best_loss:
            best_loss = va
            wait = 0
            best_net = copy.deepcopy(net.state_dict())
            best_head = copy.deepcopy(head.state_dict())
        else:
            wait += 1
            if wait >= patience:
                print(f"[early stop] at epoch {epoch} (val not improving for {wait} epochs), "
                      f"best val={best_loss:.4f}")
                break

    if epoch >= epochs and wait < patience:
        print(f"[cap reached] stopped at epoch {epochs} with val still improving "
              f"(last best={best_loss:.4f}, wait={wait}) -> raise --epochs")
    net.load_state_dict(best_net)
    head.load_state_dict(best_head)
    return best_loss