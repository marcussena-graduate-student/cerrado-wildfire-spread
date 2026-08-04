"""Google Earth Engine extraction for the Cerrado wildfire spread dataset."""

def _ausente(nome):
    '''Imagem-sentinela para produto indisponvel no dia.'''
    return ee.Image.constant(MISSING_SENTINEL).rename(nome).toFloat()


def _mais_recente(colecao):
    '''Composto mais RECENTE da coleo (corrige o .first() da v6).'''
    return colecao.sort('system:time_start', False).first()


#  Estticas (calculadas uma vez) 
_SRTM      = ee.Image('USGS/SRTMGL1_003')
_ELEVACAO  = _SRTM.select('elevation').toFloat()
_TERRENO   = ee.Terrain.products(_SRTM)
_SLOPE     = _TERRENO.select('slope').toFloat()
_ASPECT    = _TERRENO.select('aspect').toFloat()
_WORLD_POP = ee.ImageCollection('WorldPop/GP/100m/pop') \
               .filter(ee.Filter.eq('year', 2020)) \
               .mosaic().rename('world_pop').toFloat()


def get_era5_climate(date_str):
    '''Vento (velocidade/direo), temperatura, precipitao e umidade especfica.'''
    d = ee.Date(date_str)
    era5 = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR') \
             .filterDate(d, d.advance(1, 'day')).first()
    era5 = ee.Image(era5)

    u = era5.select('u_component_of_wind_10m')
    v = era5.select('v_component_of_wind_10m')
    wind_speed = u.hypot(v).rename('wind_speed').toFloat()
    wind_dir   = v.atan2(u).multiply(180.0 / math.pi).rename('wind_direction').toFloat()

    temp_max = era5.select('temperature_2m_max').subtract(273.15).rename('temperature_max').toFloat()
    temp_min = era5.select('temperature_2m_min').subtract(273.15).rename('temperature_min').toFloat()
    precip   = era5.select('total_precipitation_sum').multiply(1000).rename('precipitation').toFloat()

    td_c = era5.select('dewpoint_temperature_2m').subtract(273.15)
    e_s  = td_c.multiply(17.67).divide(td_c.add(243.5)).exp().multiply(6.112)
    pres = era5.select('surface_pressure').divide(100.0)
    sph  = e_s.multiply(0.622).divide(pres.subtract(e_s.multiply(0.378))).rename('sph').toFloat()

    return ee.Image.cat([wind_speed, wind_dir, temp_max, temp_min, precip, sph]).toFloat()


def get_pdsi(date_str):
    '''Proxy de PDSI: anomalia de precipitao acumulada 30d vs. climatologia de 10 anos atrs.'''
    start = ee.Date(date_str)
    precip_30d = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR') \
        .filterDate(start.advance(-30, 'day'), start) \
        .select('total_precipitation_sum').sum().multiply(1000)
    precip_clim = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR') \
        .filterDate(start.advance(-10, 'year').advance(-30, 'day'),
                    start.advance(-10, 'year')) \
        .select('total_precipitation_sum').sum().multiply(1000)
    return precip_30d.subtract(precip_clim) \
        .divide(precip_clim.max(ee.Image(1.0))).rename('PDSI').toFloat()


def get_lst(date_str):
    '''LST diurna MODIS MOD11A1 (escala 0.02 K). Ausente  sentinela.'''
    d = ee.Date(date_str)
    img = ee.ImageCollection('MODIS/061/MOD11A1') \
            .filterDate(d, d.advance(1, 'day')).select('LST_Day_1km').first()
    return ee.Image(ee.Algorithms.If(
        img,
        ee.Image(img).multiply(0.02).rename('LST_day').toFloat(),
        _ausente('LST_day')
    ))


def get_vegetation(date_str):
    '''NDVI/EVI MOD13A1  composto MAIS RECENTE da janela de 32 dias.'''
    end = ee.Date(date_str)
    col = ee.ImageCollection('MODIS/061/MOD13A1') \
            .filterDate(end.advance(-32, 'day'), end).select(['NDVI', 'EVI'])
    veg = _mais_recente(col)
    return ee.Image(ee.Algorithms.If(
        veg,
        ee.Image(veg).multiply(0.0001).toFloat(),
        ee.Image.cat([_ausente('NDVI'), _ausente('EVI')]).toFloat()
    ))


def get_nbr(date_str):
    '''NBR do MOD09A1  composto MAIS RECENTE da janela de 16 dias.'''
    end = ee.Date(date_str)
    col = ee.ImageCollection('MODIS/061/MOD09A1') \
            .filterDate(end.advance(-16, 'day'), end) \
            .select(['sur_refl_b02', 'sur_refl_b07'])
    mod09 = _mais_recente(col)
    return ee.Image(ee.Algorithms.If(
        mod09,
        ee.Image(mod09).normalizedDifference(['sur_refl_b02', 'sur_refl_b07'])
          .rename('NBR').toFloat(),
        _ausente('NBR')
    ))


def build_composite(date_str):
    '''16 features de entrada (dia t) + FireMask (dia t+1) na grade fixa.'''
    next_date = (datetime.strptime(date_str, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')

    prev_fire = get_fire_mask(date_str).rename('PrevFireMask')
    next_fire = get_fire_mask(next_date).rename('FireMask')

    composite = prev_fire \
        .addBands(_ELEVACAO).addBands(_SLOPE).addBands(_ASPECT) \
        .addBands(get_vegetation(date_str)) \
        .addBands(get_nbr(date_str)) \
        .addBands(get_lst(date_str)) \
        .addBands(get_era5_climate(date_str)) \
        .addBands(get_pdsi(date_str)) \
        .addBands(_WORLD_POP) \
        .addBands(next_fire) \
        .select(EXPORT_BANDS)

    # Qualquer pixel ainda mascarado vira sentinela (nunca zero silencioso)
    return snap_to_grid(composite.unmask(MISSING_SENTINEL))


print(' Features definidas (composto mais recente + sentinela de ausncia).')