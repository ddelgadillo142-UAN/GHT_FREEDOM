''' 
====
 CAPTURA MANUAL DE OBSERVACIONES REALES 2026
 Este script SOLO AGREGA datos al CSV, nunca modifica ni borra registros previos
 ====
'''
import pandas as pd
import numpy as np
import os
import datetime

#%%
'''
----
 CONFIGURACIÓN
----
'''
path_resultados_base = "C:/Users/ESTUDIANTE/Desktop/GHT/Resultados_Pronostico_2026/"
path_entradas_manuales = os.path.join(path_resultados_base, "_entradas_manuales")
os.makedirs(path_entradas_manuales, exist_ok=True)

archivo_observaciones_2026 = os.path.join(path_entradas_manuales, "observaciones_recepcion_2026.csv")
archivo_merge_2026 = os.path.join(path_resultados_base, "merged_por_bloque_base_2026.csv")

#%%
'''
----
 DEFINICIÓN DE TEMPORADAS
----
'''
TEMPORADAS_SEMANAS = {
    "T1": list(range(4, 8)),
    "T2": list(range(8, 13)),
    "T3": list(range(13, 19)),
    "T4": list(range(19, 25)),
    "T5": list(range(25, 31)),
    "T6": list(range(31, 37)),
    "T7": list(range(37, 42)),
    "T8": list(range(42, 47)),
    "T9": list(range(47, 51)),
    "T10": [51, 52, 1, 2, 3]
}

#%%
'''
----
 FUNCIONES AUXILIARES
----
'''
def semana_a_temporada(semana: int) -> str | None:
    #Devuelve T1..T10 según la definición TEMPORADAS_SEMANAS.
    try:
        s = int(semana)
    except Exception:
        return None

    for t, semanas in TEMPORADAS_SEMANAS.items():
        if s in semanas:
            return t
    return None


def _to_float_local(x):
    """
    Convierte números ingresados como:
    - 1234.56
    - "1234,56"
    - "1.234,56" (miles con punto y decimal con coma)
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan

    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)

    s = str(x).strip().replace(" ", "")
    if "," in s and "." in s:
        #asume formato 1.234,56
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    return float(s)

#%%
'''
----
 FUNCIÓN PRINCIPAL: REGISTRAR OBSERVACIÓN
----
'''
def registrar_observacion_2026(bloque, semana, grados_dia, recepcion):
    """
    Guarda una observación REAL de 2026 ingresada manualmente.
    SOLO AGREGA al CSV, nunca modifica ni borra registros previos.
    
    Parámetros:
      - bloque: nombre del bloque (ej: "Bloque_1")
      - semana: número de semana (1-52)
      - grados_dia: medida de grados día (acepta formato "1.234,56")
      - recepcion: recepción observada (acepta formato "1.234,56")
    """
    bloque = str(bloque).strip()
    semana = int(semana)
    gd = _to_float_local(grados_dia)
    rec = _to_float_local(recepcion)

    #Validaciones
    if not (1 <= semana <= 52):
        raise ValueError("Semana debe estar entre 1 y 52.")

    temporada = semana_a_temporada(semana)
    if temporada is None:
        raise ValueError(f"No se pudo asignar Temporada para semana={semana}. Revisa TEMPORADAS_SEMANAS.")

    if np.isnan(gd) or np.isnan(rec):
        raise ValueError("Grados_dia y Recepcion deben ser numéricos (no NaN).")

    #Crear nueva fila
    nueva_fila = pd.DataFrame([{
        "Fecha_Registro": datetime.datetime.now().isoformat(timespec="seconds"),
        "Bloque": bloque,
        "Año": 2026,
        "N_Semana": semana,
        "Temporada": temporada,
        "Grados_dia": gd,
        "Recepcion": rec,
        "Fuente": "MANUAL"
    }])

    # Cargar archivo existente (si existe)
    if os.path.exists(archivo_observaciones_2026):
        df_existente = pd.read_csv(archivo_observaciones_2026, sep=";", decimal=",")
        
        # Verificar si ya existe este registro exacto
        df_existente["Año"] = pd.to_numeric(df_existente["Año"], errors="coerce")
        df_existente["N_Semana"] = pd.to_numeric(df_existente["N_Semana"], errors="coerce")
        
        ya_existe = (
            (df_existente["Bloque"].astype(str).str.strip() == bloque) &
            (df_existente["Año"] == 2026) &
            (df_existente["N_Semana"] == semana)
        ).any()
        
        if ya_existe:
            print(f"ADVERTENCIA: Ya existe un registro para {bloque} - Semana {semana} ({temporada})")
            print(f"   Se agregará como registro adicional (no se modifica el anterior)")
        
        # AGREGAR (no reemplazar)
        df_final = pd.concat([df_existente, nueva_fila], ignore_index=True)
    else:
        df_final = nueva_fila

    # Guardar
    df_final.to_csv(archivo_observaciones_2026, index=False, sep=";", decimal=",")
    
    print(f"Observación guardada exitosamente:")
    print(f"   Archivo: {archivo_observaciones_2026}")
    print(f"   Bloque: {bloque}")
    print(f"   Semana: {semana} ({temporada})")
    print(f"   Grados_dia: {gd:.2f}")
    print(f"   Recepcion: {rec:.2f}")
    print(f"   Total de registros en archivo: {len(df_final)}")


def ver_observaciones_2026(bloque=None, temporada=None, usar_merge=True):
    """
    Muestra las observaciones registradas.
    - usar_merge=True  → lee merged_por_bloque_base_2026.csv (resultado de cargar_desde_excel_2026)
    - usar_merge=False → lee observaciones_recepcion_2026.csv (registros manuales)
    Si se especifica bloque y/o temporada, filtra por esos valores.
    """
    archivo = archivo_merge_2026 if usar_merge else archivo_observaciones_2026
    if not os.path.exists(archivo):
        print(f"No hay observaciones registradas aún en: {archivo}")
        return None

    df = pd.read_csv(archivo, sep=";", decimal=",")

    if bloque is not None:
        df = df[df["Bloque"].astype(str).str.strip() == str(bloque).strip()]

    if temporada is not None:
        df = df[df["Temporada"].astype(str).str.strip() == str(temporada).strip()]

    if len(df) == 0:
        print("No se encontraron observaciones con esos filtros.")
        return None

    print(f"\n{'='*90}")
    print(f"OBSERVACIONES REGISTRADAS 2026 ({'MERGE' if usar_merge else 'MANUAL'})")
    if bloque:
        print(f"Bloque: {bloque}")
    if temporada:
        print(f"Temporada: {temporada}")
    print(f"{'='*90}")
    print(df.to_string(index=False))
    print(f"\nTotal de registros: {len(df)}")

    return df


def resumen_observaciones_2026(usar_merge=True):
    """Muestra un resumen agrupado por Bloque y Temporada."""
    archivo = archivo_merge_2026 if usar_merge else archivo_observaciones_2026
    if not os.path.exists(archivo):
        print(f"No hay observaciones registradas aún en: {archivo}")
        return None

    df = pd.read_csv(archivo, sep=";", decimal=",")
    df["Recepcion"]  = pd.to_numeric(df["Recepcion"],  errors="coerce")
    df["Grados_dia"] = pd.to_numeric(df["Grados_dia"], errors="coerce")

    resumen = df.groupby(["Bloque", "Temporada"]).agg(
        Num_Observaciones=("N_Semana", "count"),
        Recepcion_Total=("Recepcion", "sum"),
        Grados_dia_Promedio=("Grados_dia", "mean")
    )

    print(f"\n{'='*90}")
    print(f"RESUMEN DE OBSERVACIONES 2026 ({'MERGE' if usar_merge else 'MANUAL'})")
    print(f"{'='*90}")
    print(resumen.to_string())
    print(f"\nTotal general de observaciones: {len(df)}")

    return resumen

def cargar_desde_excel_2026(
    path_df1: str,
    path_df4: str,
    path_gd: str = None,
    año_objetivo: int = 2026
):
    """
    Carga df1, df4 y GD, realiza el mismo merge que Script 1) y guarda
    el resultado en merged_por_bloque_base_2026.csv con exactamente las
    mismas columnas y orden que merged_por_bloque_base.csv:
      Id; Sede; Semana; Bloque; Variedad; Tallos Prog.; Recepcion; Produccion;
      Año; N_Semana; Fecha; Id_Nacional; Familia; Tipo; Zona; Sede_y; Color;
      Variedad_y; Semana_y; %Nacional; Tallos Nacional; Tallos Exportables;
      Año_Nacional; N_Semana_Nacional; Temporada; Grados_dia

    Produccion = Tallos Prog. + Recepcion

    Parámetros:
      - path_df1 : ruta al CSV de Recepción/Programación (df1)
      - path_df4 : ruta al CSV de Nacional ejecutado finca (df4)
      - path_gd  : (opcional) ruta al CSV de grados día
      - año_objetivo: año a filtrar (default 2026)
    """
    print(f"\n{'='*70}")
    print(f"CARGA DESDE CSV - AÑO {año_objetivo} (MERGE TIPO SCRIPT 1)")
    print(f"{'='*70}")

    # ── 1. Leer archivos CSV ────────────────────────────────────────────────
    df1 = pd.read_csv(path_df1, sep=";", decimal=",", thousands=".")
    df4 = pd.read_csv(path_df4, sep=";", decimal=",", thousands=".")
    print(f"df1 cargado: {len(df1)} filas | Columnas: {df1.columns.tolist()}")
    print(f"df4 cargado: {len(df4)} filas | Columnas: {df4.columns.tolist()}")

    # ── 2. Descomponer Semana (YYYYWW) → Año, N_Semana, Fecha ──────────────
    def descomponer_semana(df):
        df = df.copy()
        df["Semana"] = df["Semana"].astype(str).str.strip()
        df["Año"]      = df["Semana"].str[:4].astype(int)
        df["N_Semana"] = df["Semana"].str[4:].astype(int)
        df["Fecha"]    = pd.to_datetime(
            df["Año"].astype(str) + df["N_Semana"].astype(str).str.zfill(2) + "1",
            format="%Y%W%w"
        )
        return df

    df1 = descomponer_semana(df1)
    df4 = descomponer_semana(df4)

    # ── 3. Filtrar año objetivo ─────────────────────────────────────────────
    df1 = df1[df1["Año"] == año_objetivo].copy()
    df4 = df4[df4["Año"] == año_objetivo].copy()
    print(f"\nRegistros año {año_objetivo} → df1: {len(df1)} | df4: {len(df4)}")

    if len(df1) == 0:
        print(f"No hay datos de año {año_objetivo} en df1. Verifica el archivo.")
        return None

    # ── 4. Merge df1 × df4 por Fecha (igual que Script 1) ──────────────────
    # Asegurar tipos numéricos en claves de merge
    for col in ["Año", "N_Semana", "Bloque"]:
        df1[col] = pd.to_numeric(df1[col], errors="coerce")
        df4[col] = pd.to_numeric(df4[col], errors="coerce")

    merged = pd.merge(df1, df4, on="Fecha", how="inner", suffixes=("", "_y"))

    # ── 5. Renombrar columnas para que coincidan con merged_por_bloque_base ─
    # df1 aporta: Sede, Semana, Bloque, Variedad, Tallos Prog., Recepcion, Año, N_Semana
    # df4 aporta: Sede_y, Tipo, Familia, Zona, Color, Variedad_y, Semana_y,
    #             %Nacional, Tallos Nacional, Tallos Exportables, Año_Nacional(=Año_y), N_Semana_Nacional(=N_Semana_y)
    merged = merged.rename(columns={
        "Año_y":      "Año_Nacional",
        "N_Semana_y": "N_Semana_Nacional",
        "Bloque_y":   "Bloque_y_drop",   # columna duplicada, se descarta
    })

    # ── 6. Calcular Produccion = Tallos Prog. + Recepcion ───────────────────
    merged["Tallos Prog."] = pd.to_numeric(merged["Tallos Prog."], errors="coerce").fillna(0)
    merged["Recepcion"]    = pd.to_numeric(merged["Recepcion"],    errors="coerce").fillna(0)
    merged["Produccion"]   = merged["Tallos Prog."] + merged["Recepcion"]

    # ── 7. Asignar Temporada ────────────────────────────────────────────────
    merged["Temporada"] = merged["N_Semana"].apply(semana_a_temporada)

    # ── 8. Integrar Grados_dia ──────────────────────────────────────────────
    if path_gd is not None and os.path.exists(path_gd):
        # Detectar formato: tabla markdown (con "|") o CSV normal
        with open(path_gd, "r", encoding="latin-1", errors="replace") as f:
            primera_linea = f.readline().strip()

        if "|" in primera_linea:
            # Formato tabla markdown
            with open(path_gd, "r", encoding="utf-8", errors="ignore") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]
            table_lines = [ln for ln in lines if ln.startswith("|") and ln.endswith("|")]
            if len(table_lines) >= 3:
                header = [h.strip() for h in table_lines[0].strip("|").split("|")]
                data_lines = table_lines[2:]
                rows = []
                for ln in data_lines:
                    parts = [p.strip() for p in ln.strip("|").split("|")]
                    if len(parts) == len(header):
                        rows.append(parts)
                gd_df = pd.DataFrame(rows, columns=header)
                gd_df = gd_df.rename(columns={
                    "ZoneName": "Zona_gd", "YYYYWW": "Semana_gd",
                    "BlockCode": "Bloque", "TotalDegreeDays": "Grados_dia"
                })
                gd_df["Semana_gd"] = gd_df["Semana_gd"].astype(str).str.strip()
                gd_df["Año_gd"]    = pd.to_numeric(gd_df["Semana_gd"].str[:4], errors="coerce")
                gd_df["N_Sem_gd"]  = pd.to_numeric(gd_df["Semana_gd"].str[4:], errors="coerce")
            else:
                gd_df = pd.DataFrame()
        else:
            # Formato CSV normal — lectura robusta línea a línea para tolerar
            # filas con número de campos inconsistente
            with open(path_gd, "r", encoding="latin-1", errors="replace") as f:
                all_lines = [ln.rstrip("\n") for ln in f.readlines() if ln.strip()]

            # Detectar separador: ";" o ","
            sep_detect = ";" if ";" in all_lines[0] else ","
            header_raw = [h.strip().strip('"') for h in all_lines[0].split(sep_detect)]
            n_cols = len(header_raw)

            rows = []
            for ln in all_lines[1:]:
                parts = [p.strip().strip('"') for p in ln.split(sep_detect)]
                if len(parts) >= n_cols:
                    rows.append(parts[:n_cols])
                # filas con menos campos se descartan silenciosamente

            gd_df = pd.DataFrame(rows, columns=header_raw)

            # Normalizar nombres de columnas
            gd_df.columns = [c.strip() for c in gd_df.columns]
            col_map = {}
            yyyyww_col = None
            for c in gd_df.columns:
                cl = c.lower()
                if "bloque" in cl or "block" in cl:
                    col_map[c] = "Bloque"
                elif "yyyyww" in cl:
                    yyyyww_col = c   # columna combinada YYYYWW → descomponer después
                elif "año" in cl or "anho" in cl or "year" in cl:
                    col_map[c] = "Año_gd"
                elif "semana" in cl or "week" in cl:
                    col_map[c] = "N_Sem_gd"
                elif "degree" in cl or "grado" in cl:
                    col_map[c] = "Grados_dia"
            gd_df = gd_df.rename(columns=col_map)

            # Si existe columna YYYYWW, descomponerla en Año_gd y N_Sem_gd
            if yyyyww_col is not None:
                gd_df[yyyyww_col] = gd_df[yyyyww_col].astype(str).str.strip()
                gd_df["Año_gd"]   = pd.to_numeric(gd_df[yyyyww_col].str[:4], errors="coerce")
                gd_df["N_Sem_gd"] = pd.to_numeric(gd_df[yyyyww_col].str[4:], errors="coerce")

            print(f"GD CSV leído manualmente: {len(gd_df)} filas | Columnas: {gd_df.columns.tolist()}")

        if not gd_df.empty and "Grados_dia" in gd_df.columns:
            gd_df["Bloque"]    = pd.to_numeric(gd_df["Bloque"],    errors="coerce")
            gd_df["Año_gd"]    = pd.to_numeric(gd_df["Año_gd"],    errors="coerce")
            gd_df["N_Sem_gd"]  = pd.to_numeric(gd_df["N_Sem_gd"],  errors="coerce")
            gd_df["Grados_dia"] = (
                gd_df["Grados_dia"].astype(str)
                .str.replace('"', '', regex=False)
                .str.replace(",", ".", regex=False)
            )
            gd_df["Grados_dia"] = pd.to_numeric(gd_df["Grados_dia"], errors="coerce")

            gd_sum = gd_df.groupby(["Año_gd", "N_Sem_gd", "Bloque"], as_index=False)["Grados_dia"].sum()

            merged["Bloque"]   = pd.to_numeric(merged["Bloque"],   errors="coerce")
            merged["N_Semana"] = pd.to_numeric(merged["N_Semana"], errors="coerce")
            merged["Año"]      = pd.to_numeric(merged["Año"],      errors="coerce")

            merged = pd.merge(
                merged,
                gd_sum.rename(columns={"Año_gd": "Año", "N_Sem_gd": "N_Semana"}),
                on=["Año", "N_Semana", "Bloque"],
                how="left"
            )
            print("Grados_dia integrados correctamente.")
        else:
            merged["Grados_dia"] = np.nan
            print("No se pudo parsear GD. Grados_dia queda NaN.")
    else:
        merged["Grados_dia"] = np.nan
        print("Grados_dia no provisto o no existe. Grados_dia queda NaN.")

    # ── 9. Construir Id correlativo ─────────────────────────────────────────
    merged = merged.reset_index(drop=True)
    merged["Id"] = merged.index + 1

    # Columna Id_Nacional: si df4 tiene columna Id, usarla; si no, correlativo por Fecha
    if "Id" in df4.columns:
        # ya viene en el merge como Id_y → renombrar
        if "Id_y" in merged.columns:
            merged = merged.rename(columns={"Id_y": "Id_Nacional"})
        else:
            merged["Id_Nacional"] = np.nan
    else:
        # Asignar Id_Nacional como rank por Fecha
        merged["Id_Nacional"] = merged.groupby("Fecha").ngroup() + 1

    # ── 10. Columnas faltantes con valor por defecto ────────────────────────
    # Familia, Tipo, Zona, Color, Variedad_y, Sede_y, Semana_y vienen de df4
    # Tallos Exportables: si no existe en df4, queda NaN
    for col in ["Familia", "Tipo", "Zona", "Color", "Variedad_y", "Sede_y",
                "Semana_y", "Tallos Exportables"]:
        if col not in merged.columns:
            merged[col] = np.nan

    # Año_Nacional y N_Semana_Nacional: si no existen, copiar de Año y N_Semana
    if "Año_Nacional" not in merged.columns:
        merged["Año_Nacional"] = merged["Año"]
    if "N_Semana_Nacional" not in merged.columns:
        merged["N_Semana_Nacional"] = merged["N_Semana"].apply(lambda x: str(int(x)).zfill(2) if pd.notna(x) else np.nan)

    # ── 11. Seleccionar y ordenar columnas exactas de merged_por_bloque_base ─
    columnas_finales = [
        "Id", "Sede", "Semana", "Bloque", "Variedad",
        "Tallos Prog.", "Recepcion", "Produccion",
        "Año", "N_Semana", "Fecha",
        "Id_Nacional", "Familia", "Tipo", "Zona", "Sede_y", "Color",
        "Variedad_y", "Semana_y", "%Nacional", "Tallos Nacional",
        "Tallos Exportables", "Año_Nacional", "N_Semana_Nacional",
        "Temporada", "Grados_dia"
    ]

    # Agregar columnas faltantes como NaN antes de seleccionar
    for col in columnas_finales:
        if col not in merged.columns:
            merged[col] = np.nan

    # Eliminar columna auxiliar si existe
    if "Bloque_y_drop" in merged.columns:
        merged = merged.drop(columns=["Bloque_y_drop"])

    df_final = merged[columnas_finales].copy()
    df_final = df_final.dropna(subset=["Recepcion"])

    print(f"\nRegistros listos para guardar: {len(df_final)}")
    print(df_final.groupby(["Bloque", "Temporada"])["N_Semana"].count().to_string())

    # ── 12. Guardar merged_por_bloque_base_2026.csv ─────────────────────────
    path_salida = os.path.join(path_resultados_base, "merged_por_bloque_base_2026.csv")

    if os.path.exists(path_salida):
        df_existente = pd.read_csv(path_salida, sep=";", decimal=",")
        df_existente["Año"]      = pd.to_numeric(df_existente["Año"],      errors="coerce")
        df_existente["N_Semana"] = pd.to_numeric(df_existente["N_Semana"], errors="coerce")
        df_existente["Bloque"]   = pd.to_numeric(df_existente["Bloque"],   errors="coerce")
        antes = len(df_existente)
        df_combinado = pd.concat([df_existente, df_final], ignore_index=True)
        df_combinado = df_combinado.drop_duplicates(
            subset=["Bloque", "Año", "N_Semana"], keep="last"
        )
        df_combinado["Id"] = range(1, len(df_combinado) + 1)
        print(f"\nRegistros previos: {antes} → Total tras actualización: {len(df_combinado)}")
    else:
        df_combinado = df_final

    df_combinado.to_csv(path_salida, index=False, sep=";", decimal=",")

    print(f"Archivo guardado: {path_salida}")
    print(f"   Total registros : {len(df_combinado)}")
    print(f"   Bloques         : {sorted(df_combinado['Bloque'].dropna().unique())}")
    print(f"   Semanas         : {sorted(df_combinado['N_Semana'].dropna().unique())}")

    return df_combinado


#%%
'''
----
 EJEMPLOS DE USO
----
'''
if __name__ == "__main__":
    print("\n" + "="*90)
    print("SCRIPT DE CAPTURA MANUAL - OBSERVACIONES 2026")
    print("="*90)
    print("\nEste script está listo para usar.")
    print("\nPara registrar una observación, ejecuta en la consola de Spyder:")
    print("""
    registrar_observacion_2026(
        bloque="Bloque_1",
        semana=6,
        grados_dia="1234,5",
        recepcion="12345,6"
    )
    """)
    print("\nPara ver las observaciones registradas:")
    print("    ver_observaciones_2026()")
    print("    ver_observaciones_2026(bloque='Bloque_1')")
    print("    ver_observaciones_2026(bloque='Bloque_1', temporada='T1')")
    print("\nPara ver un resumen:")
    print("    resumen_observaciones_2026()")
    print("\n" + "="*90)

#%%
'''
----
 ZONA DE CAPTURA RÁPIDA
----
'''
# --- OPCIÓN 1: Carga desde archivos CSV (df1 y df4) ---

cargar_desde_excel_2026(
    path_df1 = "C:/Users/ESTUDIANTE/Desktop/GHT/datos_requeridos/2026/1) Datos_Recepcion_program_Devol_2.csv",
    path_df4 = "C:/Users/ESTUDIANTE/Desktop/GHT/datos_requeridos/2026/4) Datos_Nacional ejecutado finca.csv",
    path_gd  = "C:/Users/ESTUDIANTE/Desktop/GHT/datos_requeridos/2026/6) GD_por_bloque_ano_semana.csv",  # opcional
    año_objetivo = 2026
)

# Ver resultado
ver_observaciones_2026()
resumen_observaciones_2026()