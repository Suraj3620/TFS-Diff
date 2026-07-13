import torch
import torch.nn as nn
import torch.nn.functional as F

def conv3x3(in_c, out_c, s=1): return nn.Conv2d(in_c, out_c, 3, s, 1, bias=False)
def bn_relu(c): return nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(inplace=True))

class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            conv3x3(in_c, out_c), bn_relu(out_c),
            conv3x3(out_c, out_c), bn_relu(out_c)
        )
    def forward(self, x): return self.net(x)

class Up(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, in_c//2, 2, 2)
        self.conv = nn.Sequential(
            conv3x3(in_c, out_c), bn_relu(out_c),
            conv3x3(out_c, out_c), bn_relu(out_c)
        )
    def forward(self, x, skip):
        x = self.up(x)
        dh = skip.size(-2) - x.size(-2)
        dw = skip.size(-1) - x.size(-1)
        x = F.pad(x, [dw//2, dw - dw//2, dh//2, dh - dh//2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class UNetBaseline(nn.Module):
    """
    Input: in_ch channels (1 if LR only, 2 if [CT, LR]) in [-1,1]
    Output: 1 channel SR dose in [-1,1]
    """
    def __init__(self, in_ch=1, base=64):
        super().__init__()
        self.inc = Down(in_ch, base)
        self.d1  = Down(base, base*2)
        self.d2  = Down(base*2, base*4)
        self.d3  = Down(base*4, base*8)
        self.pool = nn.MaxPool2d(2)

        self.u3 = Up(base*8, base*4)
        self.u2 = Up(base*4, base*2)
        self.u1 = Up(base*2, base)
        self.outc = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(self.pool(x1))
        x3 = self.d2(self.pool(x2))
        x4 = self.d3(self.pool(x3))
        y  = self.u3(x4, x3)
        y  = self.u2(y,  x2)
        y  = self.u1(y,  x1)
        y  = self.outc(y)
        return torch.tanh(y)
