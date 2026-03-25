import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

#%%
# ---- Configuración de rutas (ajusta si hace falta) ----
path_datos = "C:/Users/ESTUDIANTE/Desktop/GHT/Resultados/"
path_resultados_base = "C:/Users/ESTUDIANTE/Desktop/GHT/Resultados_Pronostico_2026/"
os.makedirs(path_resultados_base, exist_ok=True)

path_entradas_manuales = os.path.join(path_resultados_base, "_entradas_manuales")
archivo_observaciones_2026 = os.path.join(path_entradas_manuales, "merged_por_bloque_base_2026.csv")
os.makedirs(path_entradas_manuales, exist_ok=True)

# Detectar bloques
carpetas_bloques = sorted([
    d for d in os.listdir(path_datos)
    if d.startswith("Bloque_") and os.path.isdir(os.path.join(path_datos, d))
])
print(f"Carpetas de bloques encontradas: {carpetas_bloques}")

# Temporadas -> semanas (ejemplo, mantener tal cual en tu proyecto)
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
# ---- Funciones utilitarias ----
def cargar_observaciones_2026(ruta_archivo=archivo_observaciones_2026) -> pd.DataFrame:
    """
    Carga merged_por_bloque_base_2026.csv y normaliza:
    - Bloque: asegura formato 'Bloque_N'
    - Año / N_Semana numéricos
    - Temporada string limpio
    - Grados_dia y Recepcion numéricos
    """
    if not os.path.exists(ruta_archivo):
        print(f"  [ADVERTENCIA] No se encontró el archivo 2026: {ruta_archivo}")
        return pd.DataFrame(columns=["Fecha_Registro", "Bloque", "Año", "N_Semana", "Temporada",
                                     "Grados_dia", "Recepcion", "Fuente"])

    df = pd.read_csv(ruta_archivo, sep=";", decimal=",", thousands='.', encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]

    # Normalizar Año (manejar A\u00f1o)
    if "Año" in df.columns and "A\u00f1o" not in df.columns:
        df["A\u00f1o"] = df["Año"]

    # Convertir numéricos que se usan
    for col in ["A\u00f1o", "Año", "N_Semana", "Grados_dia", "Recepcion", "Produccion"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalizar Bloque para que coincida con carpetas_bloques (Bloque_13, etc.)
    if "Bloque" in df.columns:
        # Si viene '13' => Bloque_13 ; si viene 'Bloque_13' se mantiene
        b = df["Bloque"].astype(str).str.strip()
        df["Bloque"] = b.apply(lambda x: f"Bloque_{x}" if not x.startswith("Bloque_") else x).str.strip()

    # Limpiar Temporada
    if "Temporada" in df.columns:
        df["Temporada"] = df["Temporada"].astype(str).str.strip()
    else:
        df["Temporada"] = ""

    # Si existe Año sin tilde pero no con tilde, homogeneizar
    if "Año" in df.columns and "A\u00f1o" not in df.columns:
        df["A\u00f1o"] = df["Año"]

    return df


def pronosticar_bloque_temporada_2026(path_archivo_csv, bloque_nombre, temporada):
    """
    Lee el CSV de la temporada, entrena modelos, selecciona el mejor por MAPE CV,
    genera pronóstico para las semanas faltantes de 2026, y devuelve dict con
    métricas y dataframe para graficar.
    """
    print("\n" + "=" * 70)
    print(f"PRONÓSTICO 2026: {bloque_nombre} - {temporada}")
    print(f"Archivo: {path_archivo_csv}")
    print("=" * 70)

    path_resultados_bloque = os.path.join(path_resultados_base, bloque_nombre)
    path_resultados_bt = os.path.join(path_resultados_bloque, f"Temporada_{temporada}")
    os.makedirs(path_resultados_bt, exist_ok=True)

    # Leer CSV (espera ; y coma decimal y miles con .)
    df = pd.read_csv(path_archivo_csv, sep=";", decimal=",", thousands='.', encoding='utf-8')

    # Normalizar columnas y tipos
    for col in ["N_Semana", "A\u00f1o", "Año", "Recepcion", "Grados_dia"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Año" in df.columns and "A\u00f1o" not in df.columns:
        df["A\u00f1o"] = df["Año"]

    # Capturar Tipo y Variedad del CSV (tomar el primer valor no nulo)
    tipo_bloque = df["Tipo"].dropna().iloc[0] if "Tipo" in df.columns and not df["Tipo"].dropna().empty else ""
    variedad_bloque = df["Variedad"].dropna().iloc[0] if "Variedad" in df.columns and not df["Variedad"].dropna().empty else ""

    df = df.dropna(subset=["N_Semana", "A\u00f1o", "Recepcion"])

    # Integrar observaciones manuales 2026 si las hay
    df_manual = cargar_observaciones_2026(archivo_observaciones_2026)
    df_manual_bloque = pd.DataFrame()
    if not df_manual.empty:
        # Filtro robusto (comparación case-insensitive)
        if "Bloque" in df_manual.columns and "A\u00f1o" in df_manual.columns:
            df_manual_bloque = df_manual[
                (df_manual["Bloque"].astype(str).str.strip().str.upper() == bloque_nombre.strip().upper()) &
                (df_manual["A\u00f1o"] == 2026)
            ].copy()

        if not df_manual_bloque.empty:
            print(f"  Se encontraron {len(df_manual_bloque)} filas 2026 en merged para {bloque_nombre}")

            # Para entrenamiento usamos solo las observaciones de la temporada actual
            if "Temporada" in df_manual_bloque.columns:
                df_manual_bt = df_manual_bloque[
                    df_manual_bloque["Temporada"].astype(str).str.strip() == temporada
                ].copy()
            else:
                df_manual_bt = pd.DataFrame()

            if not df_manual_bt.empty:
                # Usar Produccion si existe, sino Recepcion
                col_valor = "Produccion" if "Produccion" in df_manual_bt.columns else "Recepcion"
                cols_necesarias = ["N_Semana", "A\u00f1o", col_valor, "Grados_dia"]
                cols_existentes = [c for c in cols_necesarias if c in df_manual_bt.columns]

                df_manual_bt = df_manual_bt[cols_existentes].copy()

                # Renombrar a lo que espera el modelo (y siempre se entrena contra 'Recepcion')
                if col_valor != "Recepcion":
                    df_manual_bt = df_manual_bt.rename(columns={col_valor: "Recepcion"})

                # Asegurar numéricos
                for c in ["N_Semana", "A\u00f1o", "Recepcion", "Grados_dia"]:
                    if c in df_manual_bt.columns:
                        df_manual_bt[c] = pd.to_numeric(df_manual_bt[c], errors="coerce")

                df_manual_bt = df_manual_bt.dropna(subset=["N_Semana", "A\u00f1o", "Recepcion"])

                if not df_manual_bt.empty:
                    df = pd.concat([df, df_manual_bt], ignore_index=True)
                    df = df.sort_values(["A\u00f1o", "N_Semana"]).drop_duplicates(
                        subset=["A\u00f1o", "N_Semana"], keep="last"
                    )
                    print(f"  Observaciones 2026 de {temporada} integradas al entrenamiento: {len(df_manual_bt)}")

    semanas_temporada = TEMPORADAS_SEMANAS.get(temporada, None)

    # Guardamos observados 2026 del bloque antes de filtrar por semanas de temporada
    df_obs_2026_bloque = df[(df["A\u00f1o"] == 2026)].copy()

    # Unir manuales del bloque (si existieron)
    if not df_manual_bloque.empty:
        # Preferir Produccion si viene, sino Recepcion
        if "Produccion" in df_manual_bloque.columns:
            df_tmp = df_manual_bloque[["N_Semana", "A\u00f1o", "Produccion", "Grados_dia"]].copy()
            df_tmp = df_tmp.rename(columns={"Produccion": "Recepcion"})
        else:
            df_tmp = df_manual_bloque[["N_Semana", "A\u00f1o", "Recepcion", "Grados_dia"]].copy()

        for c in ["N_Semana", "A\u00f1o", "Recepcion", "Grados_dia"]:
            if c in df_tmp.columns:
                df_tmp[c] = pd.to_numeric(df_tmp[c], errors="coerce")
        df_tmp = df_tmp.dropna(subset=["N_Semana", "A\u00f1o", "Recepcion"])

        df_obs_2026_bloque = pd.concat([df_obs_2026_bloque, df_tmp], ignore_index=True)
        df_obs_2026_bloque = df_obs_2026_bloque.drop_duplicates(subset=["N_Semana"], keep="last")

    if semanas_temporada is not None:
        df = df[df["N_Semana"].isin(semanas_temporada)]

    if len(df) < 10:
        print(f"  Muy pocos datos ({len(df)}) para {bloque_nombre}-{temporada}. Se omite.")
        return None

    print(f"  Datos totales (histórico + 2026 integrado): {len(df)} registros")

    # Determinar semanas en 2026 ya observadas y por pronosticar (dentro de la temporada)
    observadas_2026 = set(df.loc[df["A\u00f1o"] == 2026, "N_Semana"].dropna().astype(int).tolist())
    semanas_a_pronosticar = [s for s in semanas_temporada if s not in observadas_2026]

    if len(semanas_a_pronosticar) == 0:
        print(f"  2026 ya está completo para {bloque_nombre}-{temporada}. No hay semanas por pronosticar.")
        resumen_completo = pd.DataFrame([{
            "Bloque": bloque_nombre,
            "Temporada": temporada,
            "Estado": "COMPLETO",
            "Semanas_Observadas": len(observadas_2026),
            "Semanas_Faltantes": 0
        }])
        resumen_completo.to_csv(
            os.path.join(path_resultados_bt, f"{bloque_nombre}_{temporada}_2026_completo.csv"),
            index=False, sep=";", decimal=","
        )
        return None

    # KMeans para clusterizar
    df_cluster = df.copy()
    if df_cluster["Grados_dia"].isna().any():
        media_gd_cluster = df_cluster["Grados_dia"].mean()
        df_cluster["Grados_dia"] = df_cluster["Grados_dia"].fillna(media_gd_cluster)
        print(f"   [KMeans] NaN en 'Grados_dia' imputados con media={media_gd_cluster:.4f}")

    X_cluster = df_cluster[["N_Semana", "Recepcion", "Grados_dia"]].copy()
    for col in X_cluster.columns:
        if X_cluster[col].isna().any():
            media_col = X_cluster[col].mean()
            X_cluster[col] = X_cluster[col].fillna(media_col)
            print(f"   [KMeans] NaN en '{col}' imputados con media={media_col:.4f}")

    escalador_cluster = StandardScaler()
    X_cluster_scaled = escalador_cluster.fit_transform(X_cluster)

    n_clusters = min(3, len(df))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_cluster_scaled)

    if df["Grados_dia"].isna().any():
        media_gd = df["Grados_dia"].mean()
        df["Grados_dia"] = df["Grados_dia"].fillna(media_gd)
        print(f"   [Features] NaN en 'Grados_dia' imputados con media={media_gd:.4f}")

    X = df[["N_Semana", "A\u00f1o", "Cluster", "Grados_dia"]]
    y = df["Recepcion"]

    # Modelos
    modelos = {}
    knn = KNeighborsRegressor(n_neighbors=min(5, len(X)))
    knn.fit(X, y)
    modelos["KNN"] = knn

    et = ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    et.fit(X, y)
    modelos["ExtraTrees"] = et

    lgbm = LGBMRegressor(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        verbose=-1
    )
    lgbm.fit(X, y)
    modelos["LightGBM"] = lgbm

    metricas = {}
    for nombre_modelo, modelo in modelos.items():
        if len(X) >= 10:
            cv = min(5, len(X))
            mape_scores = -cross_val_score(modelo, X, y, cv=cv, scoring='neg_mean_absolute_percentage_error')
            r2_scores = cross_val_score(modelo, X, y, cv=cv, scoring='r2')
            mae_scores = -cross_val_score(modelo, X, y, cv=cv, scoring='neg_mean_absolute_error')
            metricas[nombre_modelo] = {
                "MAPE_CV": mape_scores.mean(),
                "MAPE_CV_Std": mape_scores.std(),
                "R2_CV": r2_scores.mean(),
                "R2_CV_Std": r2_scores.std(),
                "MAE_CV": mae_scores.mean(),
                "MAE_CV_Std": mae_scores.std()
            }
        else:
            metricas[nombre_modelo] = {
                "MAPE_CV": 0,
                "MAPE_CV_Std": 0,
                "R2_CV": 0,
                "R2_CV_Std": 0,
                "MAE_CV": 0,
                "MAE_CV_Std": 0
            }
        print(f"  {nombre_modelo} (Validación Cruzada): MAPE CV = {metricas[nombre_modelo]['MAPE_CV']:.2%}")

    mejor_modelo_nombre = min(metricas.keys(), key=lambda k: metricas[k]["MAPE_CV"])
    mejor_modelo = modelos[mejor_modelo_nombre]
    print(f"  Mejor modelo: {mejor_modelo_nombre}")

    # Preparar X_2026
    semanas_2026 = np.array(semanas_a_pronosticar, dtype=int)
    prom_gd = df.groupby("N_Semana")["Grados_dia"].mean()
    gd_2026 = [prom_gd.get(s, prom_gd.mean()) for s in semanas_2026]
    prom_rec = df.groupby("N_Semana")["Recepcion"].mean()
    rec_2026_prom = [prom_rec.get(s, prom_rec.mean()) for s in semanas_2026]

    Xc_2026 = np.column_stack([semanas_2026, rec_2026_prom, gd_2026])
    Xc_2026_df = pd.DataFrame(Xc_2026, columns=["N_Semana", "Recepcion", "Grados_dia"])
    Xc_2026_scaled = escalador_cluster.transform(Xc_2026_df)
    clusters_2026 = kmeans.predict(Xc_2026_scaled)

    X_2026 = pd.DataFrame({
        "N_Semana": semanas_2026,
        "A\u00f1o": np.full_like(semanas_2026, 2026),
        "Cluster": clusters_2026,
        "Grados_dia": gd_2026
    })

    predicciones_2026 = {}
    for nombre_modelo, modelo in modelos.items():
        predicciones_2026[nombre_modelo] = modelo.predict(X_2026)

    pred_mejor = predicciones_2026[mejor_modelo_nombre]

    # Dataframes para graficar/retornar
    df_observado = df_obs_2026_bloque.copy()
    df_observado["Tipo"] = "OBSERVADO"
    df_observado["Mejor_Modelo"] = "-"
    df_observado = df_observado.rename(columns={"Recepcion": "Valor"})
    df_observado["A\u00f1o"] = 2026
    if 'Cluster' not in df_observado.columns:
        df_observado['Cluster'] = -1

    df_pronostico = pd.DataFrame({
        "N_Semana": semanas_2026,
        "Valor": pred_mejor,
        "Grados_dia": gd_2026,
        "Cluster": clusters_2026,
        "Tipo": "PRONOSTICO",
        "Mejor_Modelo": mejor_modelo_nombre,
        "A\u00f1o": np.full_like(semanas_2026, 2026)
    })

    df_para_grafica_hist = df.copy()
    df_para_grafica_hist["Tipo"] = "HISTORICO"
    df_para_grafica_hist["Valor"] = df_para_grafica_hist["Recepcion"]
    df_para_grafica_hist = df_para_grafica_hist[["N_Semana", "A\u00f1o", "Valor", "Tipo", "Cluster"]]

    df_grafica_final = pd.concat([
        df_para_grafica_hist,
        df_observado[['N_Semana', 'A\u00f1o', 'Valor', 'Tipo', 'Cluster']],
        df_pronostico[['N_Semana', 'A\u00f1o', 'Valor', 'Tipo', 'Cluster']]
    ], ignore_index=True)
    df_grafica_final = df_grafica_final.sort_values(['A\u00f1o', 'N_Semana']).reset_index(drop=True)

    # Guardar figura individual por temporada
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(1, 1, 1)

    años_historicos = sorted([a for a in df_grafica_final['A\u00f1o'].unique() if a < 2026])
    colores = plt.cm.tab10(np.linspace(0, 1, len(años_historicos) + 2))
    for i, año in enumerate(años_historicos):
        datos_año = df_grafica_final[df_grafica_final['A\u00f1o'] == año]
        ax.plot(datos_año['N_Semana'], datos_año['Valor'],
                marker='o', color=colores[i], label=f'Año {int(año)}', alpha=0.7, linewidth=1.5, markersize=4)

    if not df_observado.empty:
        ax.plot(df_observado['N_Semana'], df_observado['Valor'],
                marker='o', color='green', label='2026 Observado', linewidth=2, markersize=6)

    if not df_pronostico.empty:
        ax.plot(df_pronostico['N_Semana'], df_pronostico['Valor'],
                marker='D', color='blue', label='2026 Pronóstico', linewidth=2, markersize=7)

        for idx, row in df_pronostico.iterrows():
            per_num = idx + 1
            semana = int(row["N_Semana"])
            valor = float(row["Valor"])
            if per_num <= 6:
                ax.annotate(f"PER {per_num}\n{valor:.2f}", (semana, valor),
                            textcoords="offset points", xytext=(0, 10),
                            ha='center', fontsize=8, color='red', fontweight='bold')
            else:
                ax.annotate(f"{valor:.2f}", (semana, valor),
                            textcoords="offset points", xytext=(0, 7),
                            ha='center', fontsize=7, color='black')

    ax.set_xlabel('Semana')
    ax.set_ylabel('Recepción')
    ax.set_title(f'Recepción Histórica + 2026\n{bloque_nombre} - {temporada}')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(path_resultados_bt, f"{bloque_nombre}_{temporada}_pronostico_2026.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    # Salida
    return {
        "bloque": bloque_nombre,
        "temporada": temporada,
        "tipo": tipo_bloque,
        "variedad": variedad_bloque,
        "mejor_modelo": mejor_modelo_nombre,
        "metricas": metricas[mejor_modelo_nombre],
        "semanas_observadas": len(observadas_2026),
        "semanas_pronosticadas": len(semanas_2026),
        "pronostico_total": float(pred_mejor.sum()),
        "detalle_pronostico": list(zip(semanas_2026.tolist(), pred_mejor.tolist())),
        "datos_para_grafica": df_grafica_final,
        "df_observado_2026": df_observado,
        "df_pronostico_temp": df_pronostico
    }


#%%
# ---- Función de procesamiento por bloque (consolidado PER) ----
def procesar_bloque(bloque_seleccionado):
    path_bloque = os.path.join(path_datos, bloque_seleccionado)

    archivos_temporada = sorted([
        f for f in os.listdir(path_bloque)
        if f.startswith(bloque_seleccionado + "_T") and f.endswith(".csv")
    ])

    if len(archivos_temporada) == 0:
        print(f"No se encontraron temporadas en {bloque_seleccionado}")
        return

    print(f"\n{'#'*70}")
    print(f"  PROCESANDO BLOQUE: {bloque_seleccionado}")
    print(f"{'#'*70}")

    # Contenedores
    mape_por_temporada = {}
    tipo_por_temporada = {}
    variedad_por_temporada = {}
    lista_pronosticos = []
    lista_observados_2026 = []

    # Procesamiento por temporada
    for archivo_t in archivos_temporada:
        temporada = archivo_t.replace(".csv", "").split("_")[-1]
        if temporada not in TEMPORADAS_SEMANAS:
            print(f"Temporada desconocida en {archivo_t}. Se omite.")
            continue

        path_csv = os.path.join(path_bloque, archivo_t)
        salida = pronosticar_bloque_temporada_2026(path_csv, bloque_seleccionado, temporada)
        if salida is None:
            continue

        mape_por_temporada[temporada] = salida["metricas"]["MAPE_CV"]
        tipo_por_temporada[temporada] = salida.get("tipo", "")
        variedad_por_temporada[temporada] = salida.get("variedad", "")

        df_observed = salida["df_observado_2026"].copy()
        if not df_observed.empty:
            lista_observados_2026.append((temporada, df_observed))

        df_pron_temp = salida["df_pronostico_temp"].copy()
        if not df_pron_temp.empty:
            df_pron_temp["Temporada"] = temporada
            lista_pronosticos.append(df_pron_temp)

    if len(lista_pronosticos) == 0:
        print(f"No hay pronósticos disponibles para {bloque_seleccionado}.")
        return

    df_all_pron_full = pd.concat(lista_pronosticos, ignore_index=True)

    if "A\u00f1o" not in df_all_pron_full.columns and "Año" in df_all_pron_full.columns:
        df_all_pron_full.rename(columns={"Año": "A\u00f1o"}, inplace=True)

    df_all_pron_full = df_all_pron_full.sort_values(["N_Semana"]).drop_duplicates(
        subset=["N_Semana"], keep="last"
    ).reset_index(drop=True)

    observed_weeks_2026 = set()
    for _, df_obs in lista_observados_2026:
        observed_weeks_2026.update(df_obs.loc[:, "N_Semana"].dropna().astype(int).tolist())

    last_observed = max((int(w) for w in observed_weeks_2026), default=0)
    start_week = (last_observed + 1) if last_observed < 52 else 1

    def circular_key(week):
        return (int(week) - start_week) % 52

    df_all_pron_full["_sort_key"] = df_all_pron_full["N_Semana"].apply(circular_key)
    df_all_pron_full = df_all_pron_full.sort_values("_sort_key").reset_index(drop=True)
    df_all_pron_full.drop(columns=["_sort_key"], inplace=True)

    df_all_pron_full["PER"] = range(1, len(df_all_pron_full) + 1)

    max_per_plot = 6
    df_all_pron_plot = df_all_pron_full[df_all_pron_full["PER"] <= max_per_plot].copy()
    if df_all_pron_plot.empty:
        print(f"No hay pronósticos hasta PER 6 para {bloque_seleccionado}.")

    print(f"Se graficarán PER 1..{max_per_plot} para {bloque_seleccionado}")

    # ---- Graficar consolidado (SOLO 2026 HASTA PER 6) ----
    plt.figure(figsize=(20, 10))
    ax = plt.gca()

    df_2026_per6 = df_all_pron_full[
        (df_all_pron_full["A\u00f1o"] == 2026) & (df_all_pron_full["PER"] <= 6)
    ]

    if df_2026_per6.empty:
        print(f"No hay datos de 2026 hasta PER 6 para graficar ({bloque_seleccionado}).")
    else:
        if len(lista_observados_2026) > 0:
            df_obs_2026 = pd.concat([df_obs for _, df_obs in lista_observados_2026], ignore_index=True)
            max_week_per6 = df_2026_per6["N_Semana"].max()
            df_obs_2026 = df_obs_2026[df_obs_2026["N_Semana"] <= max_week_per6]
            df_obs_2026 = df_obs_2026.sort_values("N_Semana")

            if not df_obs_2026.empty:
                ax.plot(df_obs_2026["N_Semana"], df_obs_2026["Valor"],
                        marker='o', linestyle='--', linewidth=2, color='green',
                        label='2026 Observado', markersize=6)
                for _, r_obs in df_obs_2026.iterrows():
                    ax.annotate(f"{float(r_obs['Valor']):.0f}", (int(r_obs['N_Semana']), float(r_obs['Valor'])),
                                textcoords="offset points", xytext=(0, 8),
                                ha='center', fontsize=8, color='green')

        ax.plot(df_2026_per6["N_Semana"], df_2026_per6["Valor"],
                marker='D', linestyle='--', linewidth=1.6, color='blue',
                label='2026 Pronóstico')

        for _, fila in df_2026_per6.iterrows():
            per_num = int(fila["PER"])
            semana = int(fila["N_Semana"])
            valor = float(fila["Valor"])
            ax.annotate(f"PER {per_num}\n{valor:.2f}", (semana, valor),
                        textcoords="offset points", xytext=(0, 10),
                        ha='center', fontsize=9, fontweight='bold', color='red',
                        bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.25))

    ax.set_xlabel('Semana del Año')
    ax.set_ylabel('Recepción')
    ax.set_title(f'Pronóstico 2026 hasta PER 6 - {bloque_seleccionado}', fontsize=14)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_xticks(range(1, 53))
    if not df_2026_per6.empty:
        ax.set_xlim(1, int(df_2026_per6["N_Semana"].max()))

    plt.tight_layout()
    path_final = os.path.join(path_resultados_base, f"{bloque_seleccionado}_pronostico_2026_hasta_PER6.png")
    plt.savefig(path_final, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Gráfica guardada en: {path_final}")

    # ---- Guardar CSV per_resultados.csv (acumulativo si se procesan varios bloques) ----
    lista_anios, lista_bloques, lista_temporadas = [], [], []
    lista_semanas, lista_per, lista_recepcion = [], [], []
    lista_mape_cv, lista_grados_dia = [], []
    lista_tipo, lista_variedad = [], []

    for temporada in mape_por_temporada.keys():
        df_temp = df_all_pron_full[df_all_pron_full['Temporada'] == temporada] if 'Temporada' in df_all_pron_full.columns else df_all_pron_full
        mape_temp = mape_por_temporada[temporada]
        for _, fila in df_temp.iterrows():
            lista_anios.append(2026)
            lista_bloques.append(bloque_seleccionado)
            lista_tipo.append('Red_Rose')
            lista_variedad.append('Freedom')
            lista_temporadas.append(temporada)
            lista_semanas.append(fila['N_Semana'])
            lista_per.append(fila['PER'])
            lista_recepcion.append(fila['Valor'])
            lista_mape_cv.append(mape_temp)
            lista_grados_dia.append(fila.get('Grados_dia', float('nan')))

    df_per_bloque = pd.DataFrame({
        "AÑO": lista_anios,
        "BLOQUE": lista_bloques,
        "TIPO": lista_tipo,
        "VARIEDAD": lista_variedad,
        "TEMPORADA": lista_temporadas,
        "SEMANA": lista_semanas,
        "PER": lista_per,
        "PRODUCCION": lista_recepcion,
        "%MAPE_CV": lista_mape_cv,
        "GRADOS_DIA": lista_grados_dia
    })

    ruta_csv_per = os.path.join(path_resultados_base, "per_resultados.csv")
    # Si ya existe el archivo (modo Todos), acumular; si no, crear nuevo
    if os.path.exists(ruta_csv_per):
        df_existente = pd.read_csv(ruta_csv_per, sep=";", decimal=",", encoding="utf-8")
        # Eliminar filas previas del mismo bloque para no duplicar
        df_existente = df_existente[df_existente["BLOQUE"] != bloque_seleccionado]
        df_per_bloque = pd.concat([df_existente, df_per_bloque], ignore_index=True)

    df_per_bloque.to_csv(ruta_csv_per, sep=";", decimal=",", index=False)
    print(f"Archivo PER actualizado en: {ruta_csv_per}")
    print(f">>> Proceso terminado para {bloque_seleccionado}\n")


#%%
# ---- Bloque principal: selección de bloque(s) ----
if len(sys.argv) > 1:
    bloque_seleccionado = sys.argv[1].strip()
else:
    bloque_seleccionado = input(
        f"Ingrese el nombre del bloque a procesar (o 'Todos' para procesar todos):\n"
        f"Bloques disponibles: {carpetas_bloques}\n> "
    ).strip()

if bloque_seleccionado.strip().lower() == "todos":
    print(f"\nSe procesarán TODOS los bloques: {carpetas_bloques}")
    for bloque in carpetas_bloques:
        try:
            procesar_bloque(bloque)
        except Exception as e:
            print(f"[ERROR] Bloque {bloque} falló: {e}")
    print("\n>>> Proceso completado para TODOS los bloques.")
else:
    if bloque_seleccionado not in carpetas_bloques:
        print(f"El bloque '{bloque_seleccionado}' no se encontró en las carpetas disponibles.")
        print(f"Bloques disponibles: {carpetas_bloques}")
        raise SystemExit
    procesar_bloque(bloque_seleccionado)