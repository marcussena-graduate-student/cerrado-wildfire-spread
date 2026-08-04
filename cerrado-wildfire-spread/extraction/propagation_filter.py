"""Propagation filter: retains tiles with confirmed frontal spread."""

def _imagem_propagacao(date_str):
    '''Bandas de fogo t / t+1 / novo / novo adjacente / persistente, na grade fixa.'''
    prox = (datetime.strptime(date_str, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')

    fogo_t  = snap_to_grid(get_fire_mask(date_str).eq(1))
    fogo_t1 = snap_to_grid(get_fire_mask(prox).eq(1))

    novo     = fogo_t1.And(fogo_t.Not())
    persiste = fogo_t1.And(fogo_t)

    frente_dil = fogo_t.focal_max(radius=PROP_ADJ_RADIUS_PX, units='pixels',
                                  kernelType='square')
    novo_adj = novo.And(frente_dil)

    return ee.Image.cat([
        fogo_t.rename('fire_t'),
        fogo_t1.rename('fire_t1'),
        novo.rename('fire_novo'),
        novo_adj.rename('fire_novo_adj'),
        persiste.rename('fire_persiste'),
    ]).toFloat()


def criar_geometria_tile(lon, lat, lado_km=TILE_SIZE_KM):
    meio = (lado_km / 2.0) / 111.0
    return ee.Geometry.Rectangle([lon - meio, lat - meio, lon + meio, lat + meio])


def _validar_data(df_data, date_str):
    img = _imagem_propagacao(date_str)
    fc = ee.FeatureCollection([
        ee.Feature(criar_geometria_tile(r.lon, r.lat),
                   {'candidate_id': int(r.candidate_id)})
        for r in df_data.itertuples()
    ])
    reduzido = img.reduceRegions(collection=fc, reducer=ee.Reducer.sum(),
                                 crs=GRID_CRS, crsTransform=GRID_TRANSFORM)
    saida = []
    for feat in reduzido.getInfo()['features']:
        p = feat['properties']
        saida.append({
            'candidate_id':  p['candidate_id'],
            'fire_t_count':  p.get('fire_t'),
            'fire_t1_count': p.get('fire_t1'),
            'fire_novo':     p.get('fire_novo'),
            'fire_novo_adj': p.get('fire_novo_adj'),
            'fire_persiste': p.get('fire_persiste'),
        })
    return saida


def validar_candidatos(df, output_dir=DRIVE_OUTPUT_DIR, run_label=None, max_retries=3):
    run_label = run_label or RUN_LABEL
    caminho = os.path.join(output_dir, f'candidatos_validados_{run_label}.csv')
    datas_path = os.path.join(output_dir, f'validacao_datas_{run_label}.csv')

    if os.path.exists(caminho):
        resultados = pd.read_csv(caminho)
        datas_ok = set(pd.read_csv(datas_path)['date'].astype(str))
        print(f' Checkpoint: {len(datas_ok)} data(s), {len(resultados)} validados.')
    else:
        resultados, datas_ok = pd.DataFrame(), set()

    pendentes = sorted(set(df['date'].astype(str)) - datas_ok)
    print(f'Validando {len(pendentes)} data(s)...\n')

    acumulado = [resultados] if len(resultados) else []
    for i, data in enumerate(pendentes, 1):
        bloco = df[df['date'].astype(str) == data]
        for tentativa in range(max_retries):
            try:
                acumulado.append(pd.DataFrame(_validar_data(bloco, data)))
                datas_ok.add(data)
                break
            except Exception as e:
                if tentativa == max_retries - 1:
                    print(f'    {data} falhou: {e}')
                else:
                    time.sleep(2 ** tentativa)

        if i % 25 == 0 or i == len(pendentes):
            pd.concat(acumulado, ignore_index=True).to_csv(caminho, index=False)
            pd.DataFrame({'date': sorted(datas_ok)}).to_csv(datas_path, index=False)
            print(f'  [{i}/{len(pendentes)}] {data}')

    final = pd.concat(acumulado, ignore_index=True)
    final.to_csv(caminho, index=False)
    print(f'\n {len(final)} candidatos validados.')
    return df.merge(final, on='candidate_id', how='inner')


validados = validar_candidatos(candidatos)
validados.head()