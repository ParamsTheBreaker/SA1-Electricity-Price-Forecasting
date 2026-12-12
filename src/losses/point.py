import torch
import torch.nn.functional as F

def mse_loss(pred, target):
    return F.mse_loss(pred, target)

def mae_loss(pred, target):
    return F.l1_loss(pred, target)

def huber_loss(pred, target, delta=1.0):
    return F.huber_loss(pred, target, delta=delta)
