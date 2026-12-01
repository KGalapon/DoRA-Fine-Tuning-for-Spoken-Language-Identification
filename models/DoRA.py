import torch
import torch.nn as nn
import torch.nn.functional as F

class DoRALinear(nn.Module):
    def __init__(self, W_0,rank = 1, alpha= 1.0):
        super().__init__()

        # Base Weight
        self.W_0 = W_0
        self.W_0.requires_grad_(False)


        # Learnable Low-Rank A,B matrices (the updates to the weights)
        self.A = nn.Parameter(W_0.weight.new_empty(rank,W_0.in_features))
        nn.init.normal_(self.A, std=0.02)
        self.B = nn.Parameter(W_0.weight.new_zeros(W_0.out_features, rank))
        # the magnitude vector m is a learnable parameter with initialized 
        # as the column-wise norms

        self.m = nn.Parameter(W_0.weight.detach().norm(dim=1))

        #scale parameter
        self.s = alpha/rank

    def forward(self,x):
        # W' = W_0 + sBA
        W_upd = self.W_0.weight + self.s*(self.B @ self.A)

        # get the norm of W'
        norm = W_upd.norm(dim=1).detach().clamp_min(1e-8)

        # m ⋅ W' / ||W'||
        W_upd_norm = (self.m/norm).unsqueeze(1)*W_upd

        return F.linear(x, W_upd_norm, self.W_0.bias)




class DoRAConv(nn.Module):
    def __init__(self, W_0, rank=8, alpha=8.0):
        super().__init__()
        self.W_0 = W_0
        self.W_0.requires_grad_(False)
        # W_0.weight: (C_out, C_in, kH, kW) kH = conv kernel height, kW = conv kernel width
 
        C_out = W_0.out_channels
        k = W_0.weight[0].numel()  # scalar, C_in*kH*kW. The idea is we turn the conv2d weights tensor into a matrix of C_out by k. We add the weight update to this matrix then reshape it back
 
        self.A = nn.Parameter(W_0.weight.new_empty(rank, k))  # (r, k)
        nn.init.normal_(self.A, std=0.02)
        self.B = nn.Parameter(W_0.weight.new_zeros(C_out, rank))  # (C_out, r)
        self.m = nn.Parameter(W_0.weight.detach().flatten(1).norm(dim=1))  # (C_out,), m_i = ||W_0,i||
        self.s = alpha / rank  # scalar
 
    def get_weight(self):
        W = self.W_0.weight  # (C_out, C_in, kH, kW)
        BA = self.B @ self.A  # (C_out, r) @ (r, k) -> (C_out, k)
        BA = BA.view_as(W)  # (C_out, C_in, kH, kW)
        V = W + self.s * BA  # V = W_0 + sBA, (C_out, C_in, kH, kW)
        c = V.flatten(1).norm(dim=1).detach().clamp_min(1e-8)  # V.flatten(1): (C_out, k) -> c_i = ||V_i||, (C_out,)
        scale = (self.m / c).view(-1, 1, 1, 1)  # m_i / c_i, (C_out, 1, 1, 1)
        W_prime = scale * V  # W'_i = m_i V_i / c_i, (C_out, C_in, kH, kW)
        return W_prime
 
    def forward(self, x):  # x: (b, C_in, H, W)
        y = F.conv2d(
            x, self.get_weight(), self.W_0.bias,
            stride=self.W_0.stride, padding=self.W_0.padding,
            dilation=self.W_0.dilation, groups=self.W_0.groups,
        )  # (b, C_out, H', W')
        return y

def insert_linear_adapters(module, rank=1, alpha=1):
    for name, child in list(module.named_children()):  # list() so setattr is safe during iteration
        if isinstance(child, DoRALinear):
            continue  # already wrapped
        elif isinstance(child, nn.Linear):
            setattr(module, name, DoRALinear(child, rank, alpha))
        else:
            insert_linear_adapters(child, rank, alpha)


def insert_conv_adapters(module, rank=1, alpha=1):
    for name, child in list(module.named_children()):
        if isinstance(child, DoRAConv):
            continue  # already wrapped
        elif isinstance(child, nn.Conv2d):
            setattr(module, name, DoRAConv(child, rank, alpha))
        else:
            insert_conv_adapters(child, rank, alpha)