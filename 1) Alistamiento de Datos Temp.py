import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from functools import reduce
import os

# Leer archivo Excel
path = "C:/Users/ESTUDIANTE/Desktop/GHT/datos_requeridos/"
path1 = "C:/Users/ESTUDIANTE/Desktop/GHT/Resultados/"
PATH_RESULTADOS = "C:/Users/ESTUDIANTE/Desktop/GHT/Resultados/Historicos/"
os.makedirs(PATH_RESULTADOS, exist_ok=True)

#%%
'''
----
                    Merged por bloque base
----
'''
df1 = pd.read_csv(path + "1) Datos_Recepcion_program_Devol_2.csv", sep=";", decimal=",", thousands='.')
df4 = pd.read_csv(path + "4) Datos_Nacional_ejecutado_finca.csv", sep=";", decimal=",", thousands='.')
df6 = pd.read_csv(path + "6) GD_por_bloque_ano_semana.csv", sep=";", decimal=",", thousands='.')

print("Columnas df1:", df1.columns.tolist())
print("Columnas df4:", df4.columns.tolist())

def guardar_grafica_historico(fig, bloque, numero):
    nombre = f"historico_Bloque{bloque}_{numero}.png"
    ruta = os.path.join(PATH_RESULTADOS, nombre)
    try:
        fig.savefig(ruta, dpi=300, bbox_inches="tight")
        print(f"Guardada gráfica histórica: {ruta}")
    except Exception as e:
        print(f"Error guardando {ruta}: {e}")
    finally:
        plt.close(fig)

def cambiasem(df):
    df["Semana"] = df["Semana"].astype(str)
    df["Año"] = [str(df.Semana[j])[:4] for j in range(len(df))]
    df["N_Semana"] = [str(df.Semana[j])[4:] for j in range(len(df))]
    print(df["Año"][0], df["N_Semana"][0])
    df["Fecha"] = pd.to_datetime(df["Año"].astype(str) + df["N_Semana"].astype(str) + "1", format="%Y%W%w")
    return df

# ── CORRECCIÓN 1: Tratamiento robusto de df6 ──────────────────────────────────
df6 = df6.rename(columns={
    'Zona': 'Zona',
    'Sede': 'Sede',
    'Anho': 'Año',
    'Semana': 'N_Semana',
    'Bloque': 'Bloque',
    'Fecha': 'Fecha',
    'Total_Deegre_Days': 'Grados_dia'
})

# Tipos numéricos en columnas clave
df6['Año']      = pd.to_numeric(df6['Año'],      errors='coerce')
df6['N_Semana'] = pd.to_numeric(df6['N_Semana'], errors='coerce')
df6['Bloque']   = pd.to_numeric(df6['Bloque'],   errors='coerce')

# Limpiar Grados_dia: quitar comillas y reemplazar coma decimal por punto
df6['Grados_dia'] = (
    df6['Grados_dia'].astype(str)
      .str.replace('"', '', regex=False)
      .str.replace(',', '.', regex=False)
)
df6['Grados_dia'] = pd.to_numeric(df6['Grados_dia'], errors='coerce')

print("dtypes df6 tras limpieza:")
print(df6.dtypes)
# ──────────────────────────────────────────────────────────────────────────────

gd_bloque_promedio = df6.sort_values(by=['Año','N_Semana','Bloque'], ascending=[True, True, True])
gd_bloque_promedio = gd_bloque_promedio.groupby(['Año','N_Semana','Bloque'])['Grados_dia'].sum().reset_index()
print(gd_bloque_promedio)
print(len(gd_bloque_promedio))

gd_bloque_promedio.to_csv(path1 + "gd_bloque_promedio.csv", sep=";", index=False, decimal=",")

df4 = cambiasem(df4)
print("df4 después de cambiasem:")
print(df4.head())
df1 = cambiasem(df1)
print("df1 después de cambiasem:")
print(df1.head())

dfs1 = [df1, df4]

# Realizar el merge df1 + df4
merged_por_bloque_base = reduce(lambda left, right: pd.merge(left, right, on=["Fecha"], how="inner"), dfs1)

print("\nColumnas después del merge:")
print(merged_por_bloque_base.columns.tolist())

# Renombrar columnas
merged_por_bloque_base = merged_por_bloque_base.rename(columns={
    'Tallos Prog._x': 'Programaciones-Devoluciones',
    'Id_x': 'Id',
    'Sede_x': 'Sede',
    'Semana_x': 'Semana',
    'Variedad_x': 'Variedad',
    'Año_x': 'Año',
    'N_Semana_x': 'N_Semana',
    'Id_y': 'Id_Nacional',
    'Año_y': 'Año_Nacional',
    'N_Semana_y': 'N_Semana_Nacional'
})

print("\nColumnas después del renombramiento:")
print(merged_por_bloque_base.columns.tolist())

# ── CORRECCIÓN 2: Columna Produccion = Tallos Prog. + Recepcion ───────────────
merged_por_bloque_base['Tallos Prog.'] = pd.to_numeric(merged_por_bloque_base['Tallos Prog.'], errors='coerce').fillna(0)
merged_por_bloque_base['Recepcion']    = pd.to_numeric(merged_por_bloque_base['Recepcion'],    errors='coerce').fillna(0)
merged_por_bloque_base['Produccion']   = merged_por_bloque_base['Tallos Prog.'] + merged_por_bloque_base['Recepcion']

# Reordenar para que Produccion quede justo después de Recepcion
cols = merged_por_bloque_base.columns.tolist()
idx_rec = cols.index('Recepcion')
cols.remove('Produccion')
cols.insert(idx_rec + 1, 'Produccion')
merged_por_bloque_base = merged_por_bloque_base[cols]

print("\nColumnas con Produccion:")
print(merged_por_bloque_base[['Tallos Prog.', 'Recepcion', 'Produccion']].head())
# ──────────────────────────────────────────────────────────────────────────────

merged_por_bloque_base['N_Semana'] = pd.to_numeric(merged_por_bloque_base['N_Semana'], errors='coerce')

# Definir condiciones de temporada
ns = merged_por_bloque_base['N_Semana']

condiciones = [
    ns.between(4, 7,   inclusive="both"),
    ns.between(8, 12,  inclusive="both"),
    ns.between(13, 18, inclusive="both"),
    ns.between(19, 24, inclusive="both"),
    ns.between(25, 30, inclusive="both"),
    ns.between(31, 36, inclusive="both"),
    ns.between(37, 41, inclusive="both"),
    ns.between(42, 46, inclusive="both"),
    ns.between(47, 50, inclusive="both"),
    ns.isin([51, 52, 1, 2, 3])
]

temporadas = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10"]
merged_por_bloque_base['Temporada'] = np.select(condiciones, temporadas, default=None)
merged_por_bloque_base['Temporada'] = merged_por_bloque_base['Temporada'].astype('object')

print(merged_por_bloque_base[['N_Semana','Temporada']].dropna().head(20))
print(merged_por_bloque_base['Temporada'].value_counts(dropna=False))

# Ordenar los datos
merged_por_bloque_base_0 = merged_por_bloque_base.sort_values(by=['Año', 'N_Semana', 'Bloque'], ascending=[True, True, True])
merged_por_bloque_base_0 = merged_por_bloque_base_0[merged_por_bloque_base_0['Bloque'] != 16]
print(len(merged_por_bloque_base_0['Bloque']))

# Integrar GD — asegurar tipos int en ambos DataFrames
for c in ['Año', 'N_Semana', 'Bloque']:
    merged_por_bloque_base_0[c] = pd.to_numeric(merged_por_bloque_base_0[c], errors='coerce').astype('Int64')
    gd_bloque_promedio[c]       = pd.to_numeric(gd_bloque_promedio[c],       errors='coerce').astype('Int64')

merged_por_bloque_base = pd.merge(
    merged_por_bloque_base_0,
    gd_bloque_promedio[['Año', 'N_Semana', 'Bloque', 'Grados_dia']],
    on=['Año', 'N_Semana', 'Bloque'],
    how='left'
)

merged_por_bloque_base.to_csv(path1 + "merged_por_bloque_base.csv", sep=";", index=False, decimal=",")

# Leer el archivo CSV generado
nombre_archivo = f'{path1}merged_por_bloque_base.csv'
df_organizado = pd.read_csv(nombre_archivo, sep=';', decimal=',')

print("\nColumnas del DataFrame leído:")
print(df_organizado.columns.tolist())

# Columnas deseadas (incluye Produccion)
columnas_deseadas = ['N_Semana', 'Temporada', 'Año', 'Recepcion', 'Produccion', 'Familia', 'Bloque', 'Grados_dia']

columnas_existentes = [col for col in columnas_deseadas if col in df_organizado.columns]
print(f"\nColumnas que existen y serán extraídas: {columnas_existentes}")

if len(columnas_existentes) > 0:
    df_organizado_2 = df_organizado[columnas_existentes]
    print("\nPrimeras filas del DataFrame organizado:")
    print(df_organizado_2.head())

    print("\nCreando carpetas y guardando archivos por bloque y temporada...")
    for bloque, df_bloque in df_organizado_2.groupby('Bloque'):
        carpeta_bloque = path1 + f'Bloque_{bloque}/'
        os.makedirs(carpeta_bloque, exist_ok=True)

        nombre_df_general = f'Bloque_{bloque}_General.csv'
        df_bloque.to_csv(carpeta_bloque + nombre_df_general, index=False, sep=';', decimal=',')
        print(f'Archivo {nombre_df_general} guardado en {carpeta_bloque} con {len(df_bloque)} filas.')

        for temporada, df_temporada in df_bloque.groupby('Temporada'):
            if pd.notna(temporada):
                nombre_df_temporada = f'Bloque_{bloque}_{temporada}.csv'
                df_temporada.to_csv(carpeta_bloque + nombre_df_temporada, index=False, sep=';', decimal=',')
                print(f'  - Archivo {nombre_df_temporada} guardado con {len(df_temporada)} filas.')
else:
    print("No se encontraron las columnas deseadas en el DataFrame.")

#%%
'''
----
                Conformacion de datasets individuales por bloques
----
'''
TEMPORADAS_SEMANAS = {
    "T1":  (4,  7),
    "T2":  (8,  12),
    "T3":  (13, 18),
    "T4":  (19, 24),
    "T5":  (25, 30),
    "T6":  (31, 36),
    "T7":  (37, 41),
    "T8":  (42, 46),
    "T9":  (47, 50),
    "T10": (51, 52),
}

COLORES_TEMPORADAS = {
    "T1":  "#AED6F1",
    "T2":  "#A9DFBF",
    "T3":  "#F9E79F",
    "T4":  "#F5CBA7",
    "T5":  "#D2B4DE",
    "T6":  "#A3E4D7",
    "T7":  "#FAD7A0",
    "T8":  "#ABEBC6",
    "T9":  "#F1948A",
    "T10": "#AEB6BF"
}

def agregar_sombras_temporadas(ax, y_max):
    for temp, (s_ini, s_fin) in TEMPORADAS_SEMANAS.items():
        ax.axvspan(s_ini - 0.5, s_fin + 0.5,
                   alpha=0.25, color=COLORES_TEMPORADAS[temp],
                   label=f'_{temp}')
        ax.text((s_ini + s_fin) / 2, y_max * 0.97,
                temp, ha='center', va='top',
                fontsize=7, fontweight='bold', color='gray', alpha=0.85)

Bloques_lista = [2, 3, 4, 6, 7, 9, 12, 13, 14, 15]
years_plot = [2022, 2023, 2024, 2025]

for i in Bloques_lista:
    try:
        carpeta_bloque = path1 + f'Bloque_{i}/'
        Recepcion_Bloque = pd.read_csv(
            carpeta_bloque + f'Bloque_{i}_General.csv',
            sep=";", decimal=",", thousands='.'
        )

        Recepcion_Bloque["Año"]        = pd.to_numeric(Recepcion_Bloque["Año"],        errors="coerce")
        Recepcion_Bloque["N_Semana"]   = pd.to_numeric(Recepcion_Bloque["N_Semana"],   errors="coerce")
        Recepcion_Bloque["Recepcion"]  = pd.to_numeric(Recepcion_Bloque["Recepcion"],  errors="coerce")
        Recepcion_Bloque["Produccion"] = pd.to_numeric(Recepcion_Bloque["Produccion"], errors="coerce")

        fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
        axes = axes.ravel()
        fig.suptitle(f'Producción Histórica Bloque {i} (2022-2025)', fontsize=16, fontweight='bold')

        for idx, j in enumerate(years_plot):
            ax = axes[idx]
            datos_year = Recepcion_Bloque[Recepcion_Bloque['Año'] == j].sort_values("N_Semana")

            if len(datos_year) > 0:
                y_max = datos_year['Produccion'].max() * 1.15
                agregar_sombras_temporadas(ax, y_max)
                ax.plot(datos_year['N_Semana'], datos_year['Produccion'],
                        marker='o', linestyle='-', color='r', zorder=3, label='Producción')
                ax.set_ylim(0, y_max)
            else:
                ax.text(0.5, 0.5, f'Sin datos para {j}', ha='center', va='center', transform=ax.transAxes)
                y_max = 1

            ax.set_title(f'Año {j}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Producción')
            ax.set_xlim(0.5, 52.5)
            ax.set_xticks(range(1, 53, 4))
            ax.grid(True, alpha=0.3, linestyle='--', zorder=0)

        axes[2].set_xlabel('Semana')
        axes[3].set_xlabel('Semana')

        from matplotlib.patches import Patch
        parches = [Patch(facecolor=COLORES_TEMPORADAS[t], alpha=0.5, label=t) for t in TEMPORADAS_SEMANAS]
        linea_rec = [plt.Line2D([0], [0], color='r', marker='o', label='Producción')]

        fig.legend(handles=linea_rec + parches, loc='upper center',
                   bbox_to_anchor=(0.5, 0.94), ncol=6, fontsize=9)

        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        guardar_grafica_historico(fig, i, 1)

    except FileNotFoundError:
        print(f"Archivo Bloque_{i}_General.csv no encontrado en {carpeta_bloque}")
    except Exception as e:
        print(f"Error al procesar Bloque_{i}: {e}")