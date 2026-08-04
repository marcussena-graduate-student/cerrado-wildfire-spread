"""Feature normalization: clipping bounds and Z-score statistics."""
import numpy as np

#  Leitura dos .npz 
# Mudanas em relao  verso anterior:
#   1. Sentinela -9999  NaN antes de qualquer estatstica.
#   2. Deduplicao por candidate_id (retomada de exportao interrompida pode
#      gravar o mesmo tile em dois .tfrecord).
#   3. Campos novos da v7: fire_novo, fire_novo_adj, fire_persiste, group_key_block.
#   4. group_key agora  a DATA (no mais date+cluster).
_stats_alvo = {'invalidos': 0, 'total': 0}


def carregar_npz_como_samples(npz_files, input_features, target_feature):
    all_samples = []
    opcionais = ['trigger_source', 'group_key_block', 'fire_novo',
                 'fire_novo_adj', 'fire_persiste']

    for fpath in npz_files:
        d = np.load(fpath, allow_pickle=False)

        ordem_salva = list(d['input_features'])
        if ordem_salva != input_features:
            raise ValueError(
                f'Ordem de canais em {os.path.basename(fpath)} no bate com '
                f'INPUT_FEATURES  salvo: {ordem_salva} | esperado: {input_features}')

        X, y = d['X'], d['y']

        # Sentinela  NaN. Sem isto, -9999 entra no z-score como valor real e
        # destri a mdia/desvio do canal.
        X = np.where(X <= SENTINEL_TOL, np.nan, X)

        #  ALVO: normalizar para {-1, 0, 1} 
        # O FireMask pode chegar com QUATRO valores: 1/0 (fogo/sem fogo),
        # -1 (nuvem, no processado) e -9999 (sentinela do unmask() final da
        # extrao, onde o VNP14A1 no tem cobertura). Sem isto, o -9999 passa
        # na checagem (gt != -1) por ser finito e diferente de -1: os baselines
        # quebram com 'multiclass format is not supported', e  pior  no treino
        # a Focal faria clamp(0,1) e treinaria pixel SEM COBERTURA como
        # 'no queimou', silenciosamente.
        y_valido = np.isfinite(y) & (y > -0.5) & (y < 1.5)
        n_invalido = int((~y_valido).sum())
        if n_invalido:
            _stats_alvo['invalidos'] += n_invalido
            _stats_alvo['total'] += y.size
        y = np.where(y_valido, np.round(y), FIRE_MISSING_VALUE).astype(np.float32)

        presentes = [k for k in opcionais if k in d.files]

        for i in range(X.shape[0]):
            amostra = {feat: X[i, j] for j, feat in enumerate(input_features)}
            amostra[target_feature]      = y[i]
            amostra['group_key']         = str(d['group_key'][i])
            amostra['candidate_id']      = int(d['candidate_id'][i])
            amostra['date']              = str(d['date'][i])
            amostra['fire_t_count']      = int(d['fire_t_count'][i])
            amostra['fire_t1_count']     = int(d['fire_t1_count'][i])
            amostra['in_cerrado_strict'] = int(d['in_cerrado_strict'][i])
            amostra['centroid_lon']      = float(d['centroid_lon'][i])
            amostra['centroid_lat']      = float(d['centroid_lat'][i])
            for k in presentes:
                v = d[k][i]
                amostra[k] = str(v) if k in ('trigger_source', 'group_key_block') else int(v)
            all_samples.append(amostra)
    return all_samples


all_samples = carregar_npz_como_samples(npz_files, INPUT_FEATURES, TARGET_FEATURE)
print(f'Amostras lidas: {len(all_samples)}')
if _stats_alvo['invalidos']:
    print(f"  Pixels do alvo sem cobertura/invlidos  -1: {_stats_alvo['invalidos']} "
          f"({100*_stats_alvo['invalidos']/max(1,_stats_alvo['total']):.3f}%)")

#  Deduplicao 
vistos, unicos = set(), []
for s in all_samples:
    if s['candidate_id'] not in vistos:
        vistos.add(s['candidate_id'])
        unicos.append(s)
if len(unicos) < len(all_samples):
    print(f'  {len(all_samples) - len(unicos)} duplicata(s) removida(s) '
          f'(retomada de exportao interrompida).')
all_samples = unicos

groups = np.array([s['group_key'] for s in all_samples])
print(f'Grupos distintos (group_key = data): {len(np.unique(groups))}')


def _classe_magnitude_num(fire_t1_count):
    if fire_t1_count == 0:     return 0   # A  sem fogo em t+1
    elif fire_t1_count < 15:   return 1   # B  leve
    elif fire_t1_count < 50:   return 2   # C  moderado
    elif fire_t1_count < 150:  return 3   # D  forte
    else:                      return 4   # E  extremo

NOMES_MAGNITUDE = {0: 'A  sem fogo', 1: 'B  leve', 2: 'C  moderado',
                   3: 'D  forte', 4: 'E  extremo'}


def _recorte_central(arr, tam):
    '''Recorte central  usado para contar fogo dentro da janela que o modelo ver.'''
    if arr.shape[-1] == tam:
        return arr
    o = (arr.shape[-1] - tam) // 2
    return arr[..., o:o + tam, o:o + tam]


#  Severidade recalculada sobre a janela efetiva 
# Com recorte ativo, fire_t1_count (contado no tile 6464 inteiro) deixa de
# corresponder ao que o modelo enxerga. Estratificao do split, pesos do
# sampler e anlise por severidade precisam usar a contagem da janela real.
def contar_fogo_efetivo(sample):
    fm = sample[TARGET_FEATURE]
    if USA_CROP:
        fm = _recorte_central(fm, CROP_SIZE)
    return int(np.sum(fm == 1))

for s in all_samples:
    s['fire_efetivo'] = contar_fogo_efetivo(s)

labels_severidade = np.array([_classe_magnitude_num(s['fire_efetivo']) for s in all_samples])
dist = dict(zip(*np.unique(labels_severidade, return_counts=True)))
print(f'Severidade (janela efetiva {NET_SIZE}{NET_SIZE}): '
      + ', '.join(f'{NOMES_MAGNITUDE[k]}={v}' for k, v in sorted(dist.items())))

px_janela = NET_SIZE * NET_SIZE
dens = sum(s['fire_efetivo'] for s in all_samples) / (len(all_samples) * px_janela)
print(f'Densidade de fogo na janela efetiva: {100*dens:.3f}%   (NDWS  1,18%)')
TAXA_BASE_FOGO = float(dens)


#  Estatsticas de normalizao  SOMENTE sobre o treino 
def calcular_estatisticas(samples, indices, max_amostras=N_AMOSTRAS_STATS, seed=0):
    '''
    Percentis de clipping e mdia/desvio calculados apenas sobre `indices`
    (o split de treino da seed corrente). Subamostra as amostras porque o
    dataset completo no cabe em memria.
    '''
    rng = np.random.RandomState(seed)
    idx = (rng.choice(indices, size=max_amostras, replace=False)
           if len(indices) > max_amostras else np.asarray(indices))

    clip_bounds, feat_stats = {}, {}
    for feat in INPUT_FEATURES:
        if feat == 'PrevFireMask':
            clip_bounds[feat] = (0.0, 1.0)
            feat_stats[feat]  = (0.0, 1.0)   # no passa por z-score
            continue

        vals = np.concatenate([samples[i][feat].ravel() for i in idx]).astype(np.float64)
        vals = vals[np.isfinite(vals)]

        if len(vals) == 0:
            print(f"    '{feat}' sem valores vlidos  usando (0,1).")
            clip_bounds[feat] = (0.0, 1.0); feat_stats[feat] = (0.0, 1.0)
            continue

        lo, hi = np.percentile(vals, [0.1, 99.9])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            print(f"    '{feat}' com percentis degenerados  usando (0,1).")
            clip_bounds[feat] = (0.0, 1.0); feat_stats[feat] = (0.0, 1.0)
            continue

        clip_bounds[feat] = (float(lo), float(hi))
        v = np.clip(vals, lo, hi)
        feat_stats[feat] = (float(v.mean()), float(max(v.std(), 1e-6)))

    return clip_bounds, feat_stats


def fazer_split_grupado(groups, seed, test_size=0.2, val_frac_of_temp=0.5,
                        labels_severidade=None):
    '''
    Split treino/val/teste sem leakage: agrupa por group_key (data). Todos os
    tiles de um mesmo dia caem juntos  o que elimina tanto a sobreposio
    espacial entre tiles do mesmo dia quanto o compartilhamento do estado
    sintico do ERA5.
    '''
    indices = np.arange(len(groups))

    if labels_severidade is None:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, temp_idx = next(gss1.split(indices, groups=groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac_of_temp, random_state=seed)
        val_rel, test_rel = next(gss2.split(temp_idx, groups=groups[temp_idx]))
        return list(train_idx), list(temp_idx[val_rel]), list(temp_idx[test_rel])

    df_estrat = pd.DataFrame({'grupo': groups, 'sev': labels_severidade})
    sev_por_grupo = df_estrat.groupby('grupo')['sev'].transform('max').values

    skf1 = StratifiedGroupKFold(n_splits=max(2, round(1 / test_size)),
                                shuffle=True, random_state=seed)
    train_idx, temp_idx = next(iter(skf1.split(indices, sev_por_grupo, groups)))

    skf2 = StratifiedGroupKFold(n_splits=max(2, round(1 / val_frac_of_temp)),
                                shuffle=True, random_state=seed)
    val_rel, test_rel = next(iter(skf2.split(temp_idx, sev_por_grupo[temp_idx],
                                             groups[temp_idx])))
    return list(train_idx), list(temp_idx[val_rel]), list(temp_idx[test_rel])


REFERENCE_SEED = SPLIT_SEEDS[0]
train_idx, val_idx, test_idx = fazer_split_grupado(
    groups, REFERENCE_SEED, labels_severidade=labels_severidade)

print(f'\nSplit de referncia (seed={REFERENCE_SEED}):')
print(f'  Treino: {len(train_idx)} | Val: {len(val_idx)} | Teste: {len(test_idx)}')

print('Calculando estatsticas de normalizao sobre o TREINO de referncia...')
CLIP_BOUNDS, FEAT_STATS = calcular_estatisticas(all_samples, train_idx, seed=REFERENCE_SEED)
print('Estatsticas prontas (recalculadas por seed na Seo 9).')
