"""Model registry for the Cerrado wildfire spread benchmark."""

from .unet import UNet
from .attunet import AttUNet
from .r2unet import R2UNet
from .wpn import WPN
from .apaunet import APAUNet
from .asufm import ASUFM

MODEL_REGISTRY = {
    'U-Net':     lambda n_ch=16: UNet(in_ch=n_ch),
    'AttU-Net':  lambda n_ch=16: AttUNet(in_ch=n_ch),
    'R2U-Net':   lambda n_ch=16: R2UNet(in_ch=n_ch),
    'WPN':       lambda n_ch=16: WPN(in_ch=n_ch),
    'APAU-Net':  lambda n_ch=16: APAUNet(in_ch=n_ch),
    'ASUFM':     lambda n_ch=16: ASUFM(in_ch=n_ch),
}
