# Import required libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Polygon, Point
from datetime import datetime
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from pathlib import Path

import swmmio
from pyswmm import Simulation, Links, Nodes

import time as tm
import time
import geopandas as gpd
#####################################################################
### ---> SECCION A. Ubicar el INP para correr el modelo
ID = str(input('Inserta ID de alcaldìa: ')) # ID para la regios que se quiere estudiar
today = datetime.strptime(input('Insertar fecha: '),'%Y-%m-%d') # La fehca que se quiere simular
today_str = today.strftime('%Y-%m-%d')
year_day = today.strftime("%Y")
month_day = today.strftime("%Y-%m")

# Se localiza inputs
inp = rf'SWMM/{year_day}/{month_day}/swmm_{ID}_{today_str}/swmm_{ID}_{today_str}.inp'
model = swmmio.Model(inp)

###############################################################################################
# SECCION B. SIMULACIÓN

node_volumes = {}
previous_time = None
# Carga el indice de los objetos más importantes.
link_ids = model.inp.conduits.index.tolist()
node_ids = model.inp.junctions.index.tolist()

start_time = time.time()  # Records start time in seconds since epoch.

# Empiza la simualción.
with Simulation(inp) as sim:
    for _ in sim:
        current_time = sim.current_time
        if previous_time is not None:
            # Guarda los valores para cada paso del tiempo
            delta = (current_time - previous_time).total_seconds()
            node_volumes[current_time] = {
                node_id: Nodes(sim)[node_id].flooding * delta for node_id in node_ids
                }
    

        previous_time = current_time

    # Se crea dataframe con los valores guardados en el Dincionario
    df_flooding_volume = pd.DataFrame(node_volumes).T        
    # Se Obtiene un formato sumando horariamente los valores.
    df_flooding_volume_hourly = df_flooding_volume.resample('h').sum()

end_time = time.time()  # Records end time in seconds since epoch.
execution_time = end_time - start_time  # Calculate execution time in seconds.
df = model.nodes.__call__()  # DataFrame con nodos y coords

###################################################################################################33
# SECCION C. GUARDAR OUTPUT.

# Creamos ruta con la información de la simuación
start_simulation = model.inp.options.Value['START_DATE'] + ' ' + model.inp.options.Value['START_TIME']
end_simulation = model.inp.options.Value['END_DATE'] + ' ' + model.inp.options.Value['END_TIME']

# Info para guardar en pqueño reporte y nombre de carpeta.
start_sim = pd.Timestamp(start_simulation)
end_sim = pd.Timestamp(end_simulation)

# Se crea la nueva carpeta con la simuación.
folder_path = Path(fr"SIM/{ID}_{start_sim.strftime('%y-%m-%d')}")
folder_path.mkdir(parents=True, exist_ok=True)

# Datos para verficar como se ejecuto el modleo (caracteristicas)
summary = model.summary
with open(str(folder_path) + "/swmm_execution_log.txt", "w") as file:
    file.write(f'For sim: {ID}, on {today_str}\n \n ')
    for attr, value in summary.items():
        summary_str = "\n".join(f"{attr}:{value}" for attr, value in summary.items())
    file.write(summary_str + '\n' )
    file.write(f"Execution Time: {execution_time:.2f} seconds\n")

# Carga de frames de elementos del modelo
links_gdf = model.links.geodataframe
nodes_gdf = model.nodes.geodataframe
subcatchments_gdf = model.subcatchments.geodataframe

##########################################################################################################
# SECCION D. EXTRAER VOLUMEN TOTAL.

# - 1 Se genera el archivo csv con la información total
# --- 2. Filtrar DataFrame en ese rango ---
df_range = df_flooding_volume_hourly.loc[start_sim:end_sim]

# --- 3. Sumar volúmenes por nodo ---
df_vol = df_range.sum(axis=0).reset_index()
df_vol.columns = ["Nombre_Nodo", "Volumen_inundacion"]

# --- 4. Extraer coordenadas de nodos ---
nodes_gdf_reset = nodes_gdf.reset_index()[["Name", "geometry"]]

# Asignar CRS original (lat/lon WGS84)
nodes_gdf_reset = nodes_gdf_reset.set_crs(epsg=4326)

# Convertir a UTM (zona 14N para CDMX -> EPSG:32614)
nodes_gdf_utm = nodes_gdf_reset.to_crs(epsg=32614)
nodes_gdf_utm["X_UTM"] = nodes_gdf_utm.geometry.x
nodes_gdf_utm["Y_UTM"] = nodes_gdf_utm.geometry.y

# --- 5. Unir volúmenes con coordenadas ---
df_out = df_vol.merge(nodes_gdf_utm, left_on="Nombre_Nodo", right_on="Name")

# --- 6. Seleccionar columnas finales ---
df_out = df_out[["Nombre_Nodo", "X_UTM", "Y_UTM", "Volumen_inundacion"]]

# --- 7. Guardar a CSV ---
df_out.to_csv(folder_path / Path(f"volumen_inundacion_rango_{ID}.csv"), index=False, 
              encoding="utf-8")
print("Archivo guardado: volumen_inundacion_rango.csv")

#######################################################################################################
# SECCION E. EXTRAER VALORES DE VOLUMEN HORARIOS.
# Genera el archivo con la información horaria 

# --- 2. Filtrar solo ese día ---
df_dia = df_flooding_volume_hourly.loc[start_sim:end_sim]

# --- 3. Transponer para tener nodos como filas y horas como columnas ---
df_horas = df_dia.T.copy()  # nodos en filas, horas en columnas

# Renombrar columnas con solo la hora (ej. "00:00", "01:00", ...)
df_horas.columns = [ts.strftime("%H:%M") for ts in df_horas.columns]

# --- 4. Agregar coordenadas de nodos ---
nodes_gdf_reset = nodes_gdf.reset_index()[["Name", "geometry"]]
nodes_gdf_reset = nodes_gdf_reset.set_crs(epsg=4326)
nodes_gdf_utm = nodes_gdf_reset.to_crs(epsg=32614)
nodes_gdf_utm["X_UTM"] = nodes_gdf_utm.geometry.x
nodes_gdf_utm["Y_UTM"] = nodes_gdf_utm.geometry.y

# --- 5. Unir volúmenes con coordenadas ---
df_horas = df_horas.reset_index().rename(columns={"index": "Nombre_Nodo"})
df_out = df_horas.merge(nodes_gdf_utm, left_on="Nombre_Nodo", right_on="Name")

# --- 6. Reordenar columnas ---
cols_base = ["Nombre_Nodo", "X_UTM", "Y_UTM"]
cols_horas = [c for c in df_horas.columns if c not in ["Nombre_Nodo"]]
df_out = df_out[cols_base + cols_horas]

# --- 7. Guardar CSV ---
df_out.to_csv(folder_path / Path(f"volumen_inundacion_por_hora_{ID}.csv"), index=False, encoding="utf-8")
print(f"Archivo guardado: volumen_inundacion_por_hora.csv")