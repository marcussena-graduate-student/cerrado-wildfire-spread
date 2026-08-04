"""Loss functions for wildfire spread prediction under extreme class imbalance."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        valid = (targets != FIRE_MISSING_VALUE) & torch.isfinite(logits)
        if valid.sum() == 0:
            return logits.sum() * 0.
        lv, tv = logits[valid], targets[valid].clamp(0, 1)
        bce = F.binary_cross_entropy_with_logits(lv, tv, reduction='none')
        p_t = torch.exp(-bce)
        at  = torch.where(tv == 1, torch.full_like(tv, self.alpha),
                          torch.full_like(tv, 1 - self.alpha))
        return (at * (1 - p_t) ** self.gamma * bce).mean()


class WBCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=WBCE_POS_W, dice_weight=DICE_W, eps=1e-6):
        super().__init__()
        self.pw, self.dw, self.eps = pos_weight, dice_weight, eps

    def forward(self, logits, targets):
        valid = (targets != FIRE_MISSING_VALUE) & torch.isfinite(logits)
        if valid.sum() == 0:
            return logits.sum() * 0.
        lv, tv = logits[valid], targets[valid].clamp(0, 1)
        pv = torch.sigmoid(lv)
        w  = torch.where(tv == 1, torch.full_like(tv, self.pw), torch.ones_like(tv))
        bce = F.binary_cross_entropy_with_logits(lv, tv, weight=w)
        inter = (pv * tv).sum()
        dice  = 1. - (2. * inter + self.eps) / (pv.sum() + tv.sum() + self.eps)
        return bce + self.dw * dice


def build_criterion():
    return FocalLoss() if LOSS_FN == 'focal' else WBCEDiceLoss()


#  Mtricas pixel-exatas (inalteradas) 
def find_optimal_threshold(probs, labels):
    mask = np.isfinite(probs) & np.isfinite(labels)
    probs, labels = probs[mask], labels[mask]
    if len(labels) == 0 or np.sum(labels) == 0:
        return 0.5, 0.0
    prec, rec, thr = precision_recall_curve(labels, probs)
    f1s = 2 * (prec * rec) / (prec + rec + 1e-8)
    best = int(np.argmax(f1s))
    return float(thr[min(best, len(thr) - 1)]), float(f1s[best])


def compute_metrics(probs, labels, threshold=0.5):
    mask = np.isfinite(probs) & np.isfinite(labels)
    probs, labels = probs[mask], labels[mask]
    if len(labels) == 0:
        return {'F1': 0., 'Precision': 0., 'Recall': 0., 'IoU': 0.,
                'AUC-PR': 0., 'TP': 0, 'FP': 0, 'FN': 0}
    # Guarda: qualquer coisa fora de {0,1} aqui indica que o alvo no foi
    # normalizado na leitura (ex.: sentinela -9999 sobrevivente). Falhar com
    # mensagem clara  melhor que o 'multiclass format is not supported' do
    # sklearn, que no diz onde est o problema.
    unicos = np.unique(labels)
    if not np.all(np.isin(unicos, [0, 1])):
        raise ValueError(
            f'Rtulos no-binrios em compute_metrics: {unicos[:10]}. '
            f'O alvo deve conter apenas 0/1 aps remover FIRE_MISSING_VALUE.')

    preds = (probs >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    p  = tp / (tp + fp + 1e-8)
    r  = tp / (tp + fn + 1e-8)
    pc, rc, _ = precision_recall_curve(labels, probs)
    return {'F1': float(2 * p * r / (p + r + 1e-8)), 'Precision': float(p),
            'Recall': float(r), 'IoU': float(tp / (tp + fp + fn + 1e-8)),
            'AUC-PR': float(auc(rc, pc)), 'TP': tp, 'FP': fp, 'FN': fn}


#  Mtrica com tolerncia espacial (buffered / fuzzy F1) 
# Um falso-positivo a 1 px de fogo real  qualitativamente diferente de um a
# 30 px de distncia; a mtrica pixel-exata trata os dois igual. Aqui:
#   preciso_buf : frao das predies positivas com ALGUM fogo real a <= r px
#   recall_buf   : frao dos pixels de fogo real com ALGUMA predio a <= r px
# Com r=0 os valores coincidem exatamente com a mtrica padro  o que serve
# de teste de sanidade da implementao.
def compute_buffered_metrics(probs2d, labels2d, threshold, radius):
    if radius == 0:
        return compute_metrics(probs2d.ravel(), labels2d.ravel(), threshold)

    tp_p = n_pred = tp_r = n_real = 0
    for prob, lab in zip(probs2d, labels2d):
        valido = (lab != FIRE_MISSING_VALUE) & np.isfinite(lab) & np.isfinite(prob)
        pred = (prob >= threshold) & valido
        real = (lab == 1) & valido
        if not pred.any() and not real.any():
            continue
        real_dil = binary_dilation(real, _MOORE, iterations=radius) if real.any() else real
        pred_dil = binary_dilation(pred, _MOORE, iterations=radius) if pred.any() else pred
        tp_p   += int((pred & real_dil).sum())
        n_pred += int(pred.sum())
        tp_r   += int((real & pred_dil).sum())
        n_real += int(real.sum())

    p = tp_p / (n_pred + 1e-8)
    r = tp_r / (n_real + 1e-8)
    return {'F1': float(2 * p * r / (p + r + 1e-8)), 'Precision': float(p),
            'Recall': float(r), 'IoU': float('nan'), 'AUC-PR': float('nan'),
            'TP': tp_p, 'FP': n_pred - tp_p, 'FN': n_real - tp_r}


def _ajuste_logit(logits):
    '''Corrige o deslocamento de prior quando o treino usou sampler ponderado.'''
    if not USE_LOGIT_ADJUSTMENT:
        return logits
    pi = max(min(TAXA_BASE_FOGO, 1 - 1e-6), 1e-6)
    return logits + math.log(pi / (1 - pi))


def _forward_amp(model, x):
    '''Forward com autocast se AMP ligado; devolve logits em fp32.'''
    if USE_AMP and DEVICE.type == 'cuda':
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            out = model(x)
        return out.float()
    return model(x)


def collect_probs_labels(model, loader):
    '''Probabilidades e rtulos achatados em 1D (mtricas pixel-exatas).'''
    model.eval()
    todos_p, todos_l = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = _ajuste_logit(_forward_amp(model, x.to(DEVICE)))
            probs  = torch.sigmoid(logits).cpu().numpy().reshape(-1)
            labels = y.numpy().reshape(-1)
            valid  = labels != FIRE_MISSING_VALUE
            todos_p.append(probs[valid])
            todos_l.append(labels[valid])
    return np.concatenate(todos_p), np.concatenate(todos_l)


def collect_probs_labels_2d(model, loader):
    '''Preserva a forma (N, H, W)  necessrio para as mtricas com buffer.'''
    model.eval()
    todos_p, todos_l = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = _ajuste_logit(_forward_amp(model, x.to(DEVICE)))
            probs  = torch.sigmoid(logits).cpu().numpy()
            if probs.ndim == 4:
                probs = probs[:, 0]
            todos_p.append(probs)
            todos_l.append(y.numpy())
    return np.concatenate(todos_p), np.concatenate(todos_l)


def avaliar_completo(model, loader, threshold):
    '''Mtricas pixel-exatas + verses com buffer para cada raio configurado.'''
    probs2d, labels2d = collect_probs_labels_2d(model, loader)
    resultado = compute_metrics(probs2d.ravel(), labels2d.ravel(), threshold)
    for r in BUFFER_RADII:
        if r == 0:
            continue
        mb = compute_buffered_metrics(probs2d, labels2d, threshold, r)
        resultado[f'F1@{r}px']   = mb['F1']
        resultado[f'Prec@{r}px'] = mb['Precision']
        resultado[f'Rec@{r}px']  = mb['Recall']
    return resultado, probs2d, labels2d


print(' Losses e mtricas definidas (pixel-exatas + buffered F1).')
