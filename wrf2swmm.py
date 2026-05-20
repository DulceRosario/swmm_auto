
import numpy as np
import xarray as xr
from glob import glob
import argparse
from scipy.interpolate import griddata
from shapely import Point
import swmmio
import geopandas as gpd
from datetime import  datetime
import os

def get_monthName(number):
    month={"01":"enero", "02": "febrero", "03": "marzo", "04": "abril","05": "mayo", "06": "junio", "07":"julio", "08":"agosto", "09":"septiembre", "10":"octubre", "11":"noviembre", "12": "diciembre" }
    return month[number]

def validar_fecha(fecha_str):
    """Valida si el string tiene el formato YYYY-MM-DD y es una fecha real."""
    try:
        # Intenta parsear el string con el formato requerido
        return datetime.strptime(fecha_str, "%Y-%m-%d").date()
    except ValueError:
        # Si falla, lanza un error que argparse interceptará automáticamente
        raise argparse.ArgumentTypeError(
            f"La fecha '{fecha_str}' no tiene el formato válido (AAAA-MM-DD) o no es una fecha real."
        )

def main(date, alcaldia_id):
    #############################################################
    # SECCION A. COnfiguración del Modelo. 
    ### Revisamos la fecha de hoy
    #  
    today = date
    today_str = date.strftime("%Y-%m-%d")
    partdat=today_str.split("-")
   
    ### Cargamos output del wrf.
    data_path = f'/NFS/Salidas/WRF/'+partdat[0]+"/"+partdat[1]+"_"+ get_monthName( partdat[1]) +f"/wrfout_d03_{today_str}_00.nc"
    print(f'Archivo de entrada: {data_path}')
    data_path = glob(data_path)[0]

    ### Apertura de datos con Xarray 
    ### Forzamiento atmosferico WRF

    ds = xr.open_dataset(data_path, engine = 'netcdf4').isel(Time = slice(48))

    ### Se obtienen la precipitaciòn de la parte Convectiva y No-Conveciva
    ds['TOTRAIN'] = ds.RAINC + ds.RAINNC


    ##################################################################################3
    ### SECCION B. SELECCIONAR ESPACIO Y TIEMPO

    # Cargar modelo para la regiòn en Python 
    ID = alcaldia_id 
    inp = f'INP/{ID}/{ID}.inp'
    model = swmmio.Model(inp)

    ### Nos permitimos tener una representaciòn en Coordendas geograficas y 
    ### Una proyecciòn en UTM
    subcatchments = model.subcatchments.geodataframe.set_crs('EPSG:4326')
    subcatchments_utm = subcatchments.to_crs('EPSG:32614')

    ### Obteneos las fehcas de inicio
    start_time = ds.XTIME.data[0].astype('datetime64[s]').astype(datetime)
    start_date = start_time.strftime("%m/%d/%Y")
    start_time = start_time.strftime("%H:%M:%S")

    ### Obenemos fechas de fin
    end_time = ds.XTIME.data[-1].astype('datetime64[s]').astype(datetime)
    end_date = end_time.strftime("%m/%d/%Y")
    end_time = end_time.strftime("%H:%M:%S")

    with open(inp, 'r') as file: 
        lines = file.readlines()

        ### Comiezo de la simulaciòn
        lines[13] = lines[13][:-11] + start_date + '\n'
        lines[14] = lines[14][:-9] + start_time + '\n'

        ### Cominezo del reporte -> Pregunta si se debe cambiar
        lines[15] = lines[15][:-11] + start_date + '\n'
        lines[16] = lines[16][:-9] + start_time + '\n'

        ### Fibnalizaciòn de la Simulaciòn
        lines[17] = lines[17][:-11] + end_date + '\n'
        lines[18] = lines[18][:-9] + end_time + '\n'

    ###################################################################################################
    # SECCION C. CREAR UNA RUTA PARA LA SIMULACIÓN 
    year_day = today.strftime("%Y")
    month_day = today.strftime("%Y-%m")
    directory_name = rf'SWMM/{year_day}/{month_day}/swmm_{ID}_{today_str}/'

    if not os.path.exists(directory_name):
        os.makedirs(directory_name)
        print(f"Directory '{directory_name}' created successfully.")
    else:
        print(f"Directory '{directory_name}' already exists.")

    inp2 = directory_name + rf'swmm_{ID}_{today_str}.inp'

    with open(inp2, 'w') as file:
        file.writelines(lines)

    model = swmmio.Model(inp2)


    ### Nos permitimos tener una representaciòn en Coordendas geograficas y una proyecciòn en UTM
    subcatchments = model.subcatchments.geodataframe.set_crs('EPSG:4326')
    subcatchments_utm = subcatchments.to_crs('EPSG:32614')

    del lines

    ###############################################################################
    # SECCION D. PARAMETRIZACIÓN NUMERICA Y FISICA.
    # -> Malla para la interpolaciòn
    # -> Reproyecciòn de la malla 
    # -> Metodo de interpolaciòn

    newtime = ds.XTIME[:-1] + np.diff(ds.XTIME)/2
    newlat = ds.XLAT[:-1] + np.diff(ds.XLAT, axis = 0)/2
    newlong = ds.XLONG[:-1] + np.diff(ds.XLONG, axis = 0)/2
    rain_int = np.diff(ds.TOTRAIN.data, axis = 0)
    da_rainint = xr.DataArray(dims = ('Time', 'south_north', 'west_east'),
                            coords = dict(stag_XTIME = (['Time'], newtime.data),
                                            XLAT = (['Time', 'south_north', 'west_east'], newlat.data),
                                            XLONG = (['Time', 'south_north', 'west_east'], newlong.data)),
                                data = rain_int)

    ### Se obtienen los diferencuiales angulares para la latitud central de la malla.
    ntime, nla, nlo = da_rainint.shape
    R = 6317000
    dlamb = 500 / (np.cos(ds.CEN_LAT/180 * np.pi)* R)
    dphi = 500 / R

    new_lats, new_longs = np.arange(19, 19.7, dphi * 180 / np.pi), np.arange(-99.4, -98.3, dlamb * 180 / np.pi)

    fac = 3
    nla, nlo = new_lats.shape[0], new_longs.shape[0]
    new_XLONG, new_XLAT = np.meshgrid(new_longs, new_lats)
    n2_XLONG, n2_XLAT = np.meshgrid(np.linspace(new_longs[0], new_longs[-1], nlo*3), 
                                    np.linspace(new_lats[0], new_lats[-1], nla*3))

    del ds
    ##########################################################################################
    # SECCION E. DESARROLLO DEL ARCHIVO DE LLUVIA CON PROMEDIOS PONDERADOS.

    ### Creaciòn del archivo e lluvia.
    with open(file= directory_name + rf'rain_file.txt',mode='w') as rgfile:
    
        for nt in range(ntime):

            area_totrain = 0
            
            interp_gdf={'geometry':[],
                        'values':[]}
            time = da_rainint.stag_XTIME[nt].data

            data = da_rainint[nt]
            x, y = data.XLONG.data.flatten(), data.XLAT.data.flatten()
            data = data.data.flatten()

            interp = griddata((x,y), data, (new_XLONG, new_XLAT), method = 'cubic')

            x, y = new_XLONG.flatten(), new_XLAT.flatten()
            data = interp.flatten()
            interp = griddata((x,y), data, (n2_XLONG, n2_XLAT), method = 'nearest')

            x, y = n2_XLONG.flatten(), n2_XLAT.flatten()
            values = list(interp.flatten())
            points = [Point(k) for k in zip(x,y)]

            interp_gdf['values'] += values
            interp_gdf['geometry'] += points
            gdf = gpd.GeoDataFrame(interp_gdf) #, crs = 'EPSG:3214')

            mean_inten = 0
            for swmm_id in subcatchments['Raingage'].values:
                PointsWithIn=gdf[gdf.within(subcatchments[subcatchments.Raingage == swmm_id].union_all())]
                det = PointsWithIn.empty
                dttime=time.astype('datetime64[s]').item()
                rain_bf = mean_inten
                mean_inten=PointsWithIn['values'].mean()

                if det:
                    mean_inten = rain_bf
                    print(swmm_id)

                if mean_inten > 0: 
                    year=str(dttime.year)+' '
                    month=str(dttime.month)+' '
                    day=str(dttime.day)+' '
                    hour=str(dttime.hour)+' '
                    minute=str(dttime.minute)+' '
                    rain_gage = swmm_id

                    structure = rain_gage + ' ' + year + month + day + hour + minute + str(mean_inten)
        
                    area_totrain += mean_inten
                    rgfile.write(structure+'\n')

              
        if dttime :
            print(f'Para {year}/{month}/{day} la precipitaciòn fue de {area_totrain}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ejemplo de uso:  python  wrf2swmm.py --fecha=2025-07-21 --alcaldia=CO|AZ") 
    parser.add_argument("--fecha", type=validar_fecha, required=True, help="fecha a procesar en formato AAAA-MM-DD (ej: 2026-05-20)")
    parser.add_argument("--alcaldias", type=str, nargs='+', default=['CO', 'AZ','BJ','IZC','MH','TH'], choices=['CO', 'AZ','BJ','IZC','MH','TH'], help="ID de alcaldía a procesar")
    args = parser.parse_args()

    for alcaldia in args.alcaldias:
        print(f'Procesando alcaldía: {alcaldia} para la fecha: {args.fecha}')
        main(args.fecha, alcaldia)