"""
'''
DBSCAN clustering of daily fire detections into fire events.

'''DBSCAN clustering of daily fire detections into fire events.'''

#  Dataset Brasileiro de Queimadas -- Exportao GEE **v7**

Pipeline de extrao multimodal (VIIRS, MODIS, SRTM, ERA5-Land, WorldPop) para
*next-day wildfire spread* no bioma Cerrado, exportando **TFRecord GZIP**.

---

##  Correo crtica em relao  v6 -- leia antes de rodar

'''

A v6 usava `ee.Image.sample(numPixels=10000)` para achar os pixels de fogo do dia.
**`numPixels` no significa "at N pixels de fogo".** Ele sorteia N pixels da
regio *inteira* e depois descarta os mascarados. Como a imagem estava mascarada
para fogo, o sorteio acontecia sobre ~2 milhes de pixels do Cerrado e sobreviviam
apenas os poucos que calhavam de cair em fogo.

Efeito medido no diagnstico: **~200 pixels de fogo em 34 dias de estao seca**,
quando o esperado  da ordem de 1.000+ por dia. O pipeline capturava
**~0,5% do fogo existente**.

Consequncias em cascata que isso produziu na v6:

| Sintoma | Causa real |
|---|---|
| Todo cluster com 12 pixels | pontos sorteados quase nunca caem a <10 km |
| `min_samples >= 3` gerava zero clusters | idem |
| `N_POS_PER_CLUSTER=20` nunca vinculava | no existia cluster grande |
| 12.146 `group_key` para 12.526 amostras | 1 grupo por tile -> `GroupShuffleSplit` ~ split aleatrio |
| Dataset "enxuto" | atribudo  amostragem sem reposio; a causa era o sampling |

**A v7 substitui isso por varredura exaustiva do raster** (`computePixels` em
blocos + `np.nonzero` local): determinstica, sem sorteio, sem limite de
`getInfo()`.

---

## Demais mudanas da v7

1. **Checagem de sanidade obrigatria** (Seo 7). A ausncia dela  o motivo de o
   bug ter sobrevivido a seis verses. Agora o pipeline **aborta** se a densidade
   de fogo estiver fora da ordem de grandeza esperada.
2. **DBSCAN com mtrica haversine** -- corrige a anisotropia de usar distncia
   euclidiana em graus (erro de 38% entre 5S e 24S).
3. **Separao mnima entre ncoras** (`MIN_ANCHOR_SEP_KM`). Na v6, tiles do mesmo
   cluster tinham sobreposio mdia de **0,996** (quase-duplicatas). Com 64 km de
   lado, exigir 32 km entre ncoras limita a sobreposio a <=25% de rea.
4. **Estatsticas de propagao nos metadados** (`fire_novo`, `fire_novo_adj`,
   `fire_persiste`), calculadas na mesma chamada `reduceRegions` da validao --
   custo marginal zero. Permite filtrar por qualquer critrio **sem re-extrair**.
5. **Alinhamento temporal corrigido.** A v6 usava `.first()` numa coleo filtrada,
   que devolve o composto **mais antigo** da janela (NDVI de at 32 dias de
   defasagem). A v7 ordena por tempo decrescente e pega o **mais recente**.
6. **Fallback deixou de ser zero.** Na v6, produto ausente virava `ee.Image(0)` --
   um LST de 0 K, um NDVI de 0, valores fisicamente absurdos que entravam no
   z-score como dado real. A v7 usa o sentinela `MISSING_SENTINEL = -9999.0`,
   que o lado do benchmark converte para `NaN`.
7. **`group_key = date`** (deciso do projeto). Tambm  gravado
   `group_key_block` (bloco espacial  ms) como metadado extra, para permitir
   trocar de estratgia de split depois **sem re-extrair**.
8. **Teto de dataset com subamostragem estratificada** por ano  severidade.
9. **Perodo 20152024**, alinhado ao texto do artigo.

---

##  ORDEM DE EXECUO (mudou em relao  v6)

Na v6 a ordem era extrair -> diagnosticar. Como os clusters eram degenerados,
qualquer escolha de `eps`/`min_samples` era feita sobre um artefato.

**Na v7 o diagnstico vem primeiro:**

1. Sees 17 (setup, features, busca exaustiva de fogo)
2. **Seo 8 -- DIAGNSTICO.** Rode e leia as tabelas.
3. Preencha `EPS_KM`, `MIN_SAMPLES`, `N_POS_PER_CLUSTER` na Seo 3.
4. Sees 913 (candidatos, validao, filtro, exportao).

"""
