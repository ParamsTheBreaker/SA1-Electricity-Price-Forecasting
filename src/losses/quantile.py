import torch

def pinball_loss(pred, target, quantiles):
    """
    pred: [B, pred_len, Q]
    target: [B, pred_len]
    quantiles: tuple of length Q
    """
    target = target.unsqueeze(-1)  # [B, pred_len, 1]
    q = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype).view(1, 1, -1)
    err = target - pred
    loss = torch.maximum(q * err, (q - 1) * err)
    return loss.mean()