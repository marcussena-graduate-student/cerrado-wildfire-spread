"""APAU-Net architecture for wildfire spread segmentation."""
import torch
import torch.nn as nn

# ════════════════════════════════════════════════════════════════
#  BLOCOS COMUNS (CNN)
# ════════════════════════════════════════════════════════════════
class ConvBlock(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in,  ch_out, 3, 1, 1), nn.BatchNorm2d(ch_out), nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, 3, 1, 1), nn.BatchNorm2d(ch_out), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)

class UpConv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ch_in, ch_out, 3, 1, 1), nn.BatchNorm2d(ch_out), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.up(x)

class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x):
        return x * self.psi(self.relu(self.W_g(g) + self.W_x(x)))

class RecurrentBlock(nn.Module):
    def __init__(self, ch_out, t=2):
        super().__init__()
        self.t = t
        self.conv = nn.Sequential(nn.Conv2d(ch_out, ch_out, 3, 1, 1),
                                   nn.BatchNorm2d(ch_out), nn.ReLU(inplace=True))
    def forward(self, x):
        x1 = self.conv(x)
        for _ in range(1, self.t): x1 = self.conv(x + x1)
        return x1

class RRCNNBlock(nn.Module):
    def __init__(self, ch_in, ch_out, t=2):
        super().__init__()
        self.proj = nn.Conv2d(ch_in, ch_out, 1)
        self.rcnn = nn.Sequential(RecurrentBlock(ch_out, t), RecurrentBlock(ch_out, t))
    def forward(self, x):
        x = self.proj(x); return x + self.rcnn(x)

print('Blocos CNN definidos.')


# ── APAU-Net (Zakari et al. 2025) — ASPCBlock corrigido ──────────
# Correção em relação ao notebook anterior:
#   - Adicionada convolução inicial de projeção ch_in → ch_out
#     antes das branches dilatadas (presente na Fig.4 do paper)
#   - Dropout aplicado no forward (antes era definido mas não chamado)
class ASPCBlock(nn.Module):
    def __init__(self, ch_in, ch_out, dropout=0.3):
        super().__init__()
        # Todas as branches operam sobre ch_in diretamente
        self.d1 = nn.Conv2d(ch_in, ch_out, 3, 1, 1, dilation=1)
        self.d2 = nn.Conv2d(ch_in, ch_out, 3, 1, 2, dilation=2)
        self.d3 = nn.Conv2d(ch_in, ch_out, 3, 1, 3, dilation=3)
        self.d4 = nn.Conv2d(ch_in, ch_out, 1)
        self.bn   = nn.BatchNorm2d(ch_out)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout)
        self.sc = nn.Conv2d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x):
        out = self.d1(x) + self.d2(x) + self.d3(x) + self.d4(x)
        out = self.drop(self.relu(self.bn(out)))
        return out + self.sc(x)


class APAUNet(nn.Module):
    def __init__(self, in_ch=N_CHANNELS):
        super().__init__()
        self.pool=nn.MaxPool2d(2,2)
        self.e1=ASPCBlock(in_ch,64); self.e2=ASPCBlock(64,128)
        self.e3=ASPCBlock(128,256);  self.e4=ASPCBlock(256,512); self.e5=ASPCBlock(512,1024)
        def up(ci, co): return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(ci,co,3,1,1), nn.BatchNorm2d(co), nn.ReLU(True))
        self.u5=up(1024,512); self.a5=AttentionBlock(512,512,256); self.d5=ConvBlock(1024,512)
        self.u4=up(512,256);  self.a4=AttentionBlock(256,256,128); self.d4=ConvBlock(512,256)
        self.u3=up(256,128);  self.a3=AttentionBlock(128,128,64);  self.d3=ConvBlock(256,128)
        self.u2=up(128,64);   self.a2=AttentionBlock(64,64,32);    self.d2=ConvBlock(128,64)
        self.out=nn.Conv2d(64,1,1)
    def forward(self, x):
        e1=self.e1(x); e2=self.e2(self.pool(e1)); e3=self.e3(self.pool(e2))
        e4=self.e4(self.pool(e3)); e5=self.e5(self.pool(e4))
        d5=self.u5(e5); d=self.d5(torch.cat([self.a5(d5,e4),d5],1))
        d4=self.u4(d);  d=self.d4(torch.cat([self.a4(d4,e3),d4],1))
        d3=self.u3(d);  d=self.d3(torch.cat([self.a3(d3,e2),d3],1))
        d2=self.u2(d);  d=self.d2(torch.cat([self.a2(d2,e1),d2],1))
        return self.out(d).squeeze(1)

print('APAU-Net definido (ASPCBlock corrigido).')

