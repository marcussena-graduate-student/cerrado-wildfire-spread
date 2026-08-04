"""WildfireDataset and group-aware splitting for the Cerrado benchmark."""
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold

class WildfireDataset(Dataset):
    '''
    Dataset PyTorch com recorte espacial opcional.

    Ordem das operaes: augmentao geomtrica (no tile completo)  recorte.
    Recortar depois da rotao evita que o recorte "veja" apenas um canto fixo
    do tile rotacionado.

    O modo de recorte difere entre treino e avaliao:
      - treino     : aleatrio   quebra o vis posicional documentado por
                     Fitzgerald et al. e funciona como augmentao real
      - val/teste  : central     determinstico; recorte aleatrio na avaliao
                     injetaria rudo que se confundiria com diferena entre modelos
    '''

    def __init__(self, samples, indices, augment=False, crop_mode=None):
        self.samples   = samples
        self.indices   = indices
        self.augment   = augment
        self.crop_mode = crop_mode or (CROP_MODE_TRAIN if augment else CROP_MODE_EVAL)

    def _preprocess(self, arr, feat):
        lo, hi    = CLIP_BOUNDS[feat]
        mu, sigma = FEAT_STATS[feat]
        arr = np.nan_to_num(arr, nan=mu, posinf=hi, neginf=lo)
        arr = np.clip(arr.astype(np.float32), lo, hi)
        if feat != 'PrevFireMask':
            arr = (arr - mu) / (sigma + 1e-8)
        return arr

    def _offset_recorte(self, lado):
        livre = lado - CROP_SIZE
        if livre <= 0:
            return 0, 0
        if self.crop_mode == 'random':
            return random.randint(0, livre), random.randint(0, livre)
        return livre // 2, livre // 2

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        sample = self.samples[self.indices[i]]

        raw = {}
        for feat in INPUT_FEATURES:
            arr = sample[feat].copy()
            if feat == 'PrevFireMask':
                arr = np.where((arr == FIRE_MISSING_VALUE) | np.isnan(arr), 0.0, arr)
            raw[feat] = arr.astype(np.float32)

        y = sample[TARGET_FEATURE].copy().astype(np.float32)
        y = np.where(np.isnan(y), FIRE_MISSING_VALUE, y)

        #  Augmentao geomtrica 
        if self.augment:
            k      = random.randint(0, 3)
            flip_h = random.random() > 0.5
            flip_v = random.random() > 0.5

            if k > 0:
                for feat in raw:
                    raw[feat] = np.rot90(raw[feat], k, axes=(0, 1)).copy()
                y = np.rot90(y, k, axes=(0, 1)).copy()
            if flip_h:
                for feat in raw:
                    raw[feat] = np.flip(raw[feat], axis=1).copy()
                y = np.flip(y, axis=1).copy()
            if flip_v:
                for feat in raw:
                    raw[feat] = np.flip(raw[feat], axis=0).copy()
                y = np.flip(y, axis=0).copy()

            # Canais direcionais precisam de correo angular aps rotao/flip
            for feat in ANGLE_FEATURES:
                if feat in raw:
                    raw[feat] = _correct_angle_array(raw[feat], feat, k, flip_h, flip_v)

        #  Recorte espacial 
        if USA_CROP:
            oy, ox = self._offset_recorte(y.shape[0])
            for feat in raw:
                raw[feat] = raw[feat][oy:oy + CROP_SIZE, ox:ox + CROP_SIZE]
            y = y[oy:oy + CROP_SIZE, ox:ox + CROP_SIZE]

        x = np.stack([self._preprocess(raw[f], f) for f in INPUT_FEATURES], axis=0)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
