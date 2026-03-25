'''
====
    GHT — API Pronóstico de Producción 2026
    FastAPI + Frontend HTML embebido
====
'''
import os, shutil, subprocess, sys, datetime, asyncio, threading, socket as _socket
import pandas as pd
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                Paragraph, Spacer, Image, PageBreak, HRFlowable)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# ══════════════════════════════════════════════════════════════
#  RUTAS BASE
# ══════════════════════════════════════════════════════════════
BASE_DIR             = "C:/Users/ESTUDIANTE/Desktop/GHT"
PATH_DATOS_REQ       = os.path.join(BASE_DIR, "datos_requeridos/2026")
PATH_RESULTADOS      = os.path.join(BASE_DIR, "Resultados_Pronostico_2026")
PATH_RESULTADOS_HIST = os.path.join(PATH_RESULTADOS, "Historicos")
PATH_ENTRADAS        = os.path.join(PATH_RESULTADOS, "_entradas_manuales")
PDF_FINAL            = os.path.join(PATH_RESULTADOS, "Reporte_GHT_2026.pdf")
CSV_PER              = os.path.join(PATH_RESULTADOS, "per_resultados.csv")

PATH_DF1 = os.path.join(PATH_DATOS_REQ, "1) Datos_Recepcion_program_Devol 2.csv")
PATH_DF4 = os.path.join(PATH_DATOS_REQ, "4) Datos_Nacional ejecutado finca.csv")
PATH_GD  = os.path.join(PATH_DATOS_REQ, "6) GD_por_bloque_ano_semana.csv")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_1   = os.path.join(SCRIPT_DIR, "1) Alistamiento de Datos Temp.py")
SCRIPT_2   = os.path.join(SCRIPT_DIR, "2) Captura_2026.py")
SCRIPT_3   = os.path.join(SCRIPT_DIR, "3) KMeans_KNN_ETR_GD_LGBM.py")

for p in [PATH_DATOS_REQ, PATH_RESULTADOS, PATH_RESULTADOS_HIST, PATH_ENTRADAS]:
    os.makedirs(p, exist_ok=True)

BLOQUES_DISPONIBLES = [
    "Bloque_2","Bloque_3","Bloque_4","Bloque_6","Bloque_7",
    "Bloque_9","Bloque_12","Bloque_13","Bloque_14","Bloque_15"
]

# ══════════════════════════════════════════════════════════════
#  APP FASTAPI
# ══════════════════════════════════════════════════════════════
app = FastAPI(title="GHT API", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ══════════════════════════════════════════════════════════════
#  FRONTEND HTML
# ══════════════════════════════════════════════════════════════
HTML_UI = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GHT — Pronóstico 2026</title>
<style>
  :root {
    --verde:   #2ecc71; --verde-d: #27ae60;
    --azul:    #2980b9; --azul-d:  #1a5276;
    --rojo:    #e74c3c; --gris:    #ecf0f1;
    --texto:   #2c3e50; --blanco:  #ffffff;
    --sombra:  0 4px 20px rgba(0,0,0,.12);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #f0f4f8; color: var(--texto); }

  /* HEADER */
  header {
    background: linear-gradient(135deg, var(--azul-d) 0%, var(--azul) 100%);
    color: var(--blanco); padding: 22px 40px;
    display: flex; align-items: center; gap: 18px;
    box-shadow: var(--sombra);
  }
  header .logo { font-size: 2.4rem; }
  header h1 { font-size: 1.5rem; font-weight: 700; }
  header p  { font-size: .85rem; opacity: .85; margin-top: 3px; }

  /* LAYOUT */
  main { max-width: 960px; margin: 36px auto; padding: 0 20px; }

  /* CARDS */
  .card {
    background: var(--blanco); border-radius: 14px;
    box-shadow: var(--sombra); padding: 28px 32px; margin-bottom: 24px;
  }
  .card h2 {
    font-size: 1.05rem; font-weight: 700; color: var(--azul-d);
    border-left: 4px solid var(--azul); padding-left: 10px; margin-bottom: 20px;
  }

  /* PIPELINE STEPS */
  .steps { display: flex; gap: 0; margin-bottom: 24px; }
  .step {
    flex: 1; text-align: center; padding: 10px 6px;
    background: var(--gris); font-size: .78rem; font-weight: 600;
    color: #7f8c8d; border-right: 2px solid #dde;
    transition: background .3s, color .3s;
  }
  .step:last-child { border-right: none; border-radius: 0 8px 8px 0; }
  .step:first-child { border-radius: 8px 0 0 8px; }
  .step.active   { background: var(--azul);   color: var(--blanco); }
  .step.done     { background: var(--verde);  color: var(--blanco); }
  .step.error    { background: var(--rojo);   color: var(--blanco); }
  .step .num { font-size: 1.1rem; display: block; margin-bottom: 3px; }

  /* FORM */
  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .form-group { display: flex; flex-direction: column; gap: 6px; }
  .form-group.full { grid-column: 1 / -1; }
  label { font-size: .82rem; font-weight: 600; color: #555; }
  input[type=file], select {
    border: 2px dashed #bdc3c7; border-radius: 8px; padding: 10px 12px;
    font-size: .85rem; background: #fafbfc; cursor: pointer;
    transition: border-color .2s;
  }
  input[type=file]:hover, select:hover { border-color: var(--azul); }
  select { border-style: solid; cursor: pointer; }

  /* BLOQUES CHECKBOXES */
  .bloques-grid {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-top: 6px;
  }
  .bloque-cb {
    display: flex; align-items: center; gap: 6px;
    background: var(--gris); border-radius: 8px; padding: 7px 10px;
    cursor: pointer; font-size: .82rem; font-weight: 600;
    border: 2px solid transparent; transition: all .2s; user-select: none;
  }
  .bloque-cb input { accent-color: var(--azul); width: 15px; height: 15px; }
  .bloque-cb:has(input:checked) { border-color: var(--azul); background: #d6eaf8; }
  .sel-all { font-size: .78rem; color: var(--azul); cursor: pointer; text-decoration: underline; margin-bottom: 6px; display: inline-block; }

  /* BOTONES */
  .btn-row { display: flex; gap: 12px; margin-top: 22px; flex-wrap: wrap; }
  .btn {
    padding: 12px 28px; border: none; border-radius: 9px;
    font-size: .9rem; font-weight: 700; cursor: pointer;
    transition: transform .15s, box-shadow .15s; display: flex; align-items: center; gap: 8px;
  }
  .btn:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(0,0,0,.18); }
  .btn:active { transform: translateY(0); }
  .btn-primary { background: linear-gradient(135deg, var(--azul), var(--azul-d)); color: var(--blanco); }
  .btn-success { background: linear-gradient(135deg, var(--verde), var(--verde-d)); color: var(--blanco); }
  .btn-outline { background: var(--blanco); color: var(--azul); border: 2px solid var(--azul); }
  .btn:disabled { opacity: .5; cursor: not-allowed; transform: none; }

  /* LOG */
  #log-box {
    background: #1e2a38; color: #a8d8a8; font-family: 'Courier New', monospace;
    font-size: .78rem; border-radius: 10px; padding: 16px 18px;
    max-height: 260px; overflow-y: auto; display: none; margin-top: 18px;
    line-height: 1.6;
  }
  #log-box.visible { display: block; }
  .log-ok    { color: #2ecc71; }
  .log-err   { color: #e74c3c; }
  .log-info  { color: #3498db; }
  .log-warn  { color: #f39c12; }

  /* SPINNER */
  .spinner {
    display: inline-block; width: 18px; height: 18px;
    border: 3px solid rgba(255,255,255,.4);
    border-top-color: #fff; border-radius: 50%;
    animation: spin .7s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* RESULTADOS */
  #resultados { display: none; }
  #resultados.visible { display: block; }
  .result-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
  .result-btn {
    display: flex; align-items: center; gap: 12px;
    background: var(--gris); border-radius: 10px; padding: 16px 20px;
    text-decoration: none; color: var(--texto); font-weight: 600;
    border: 2px solid transparent; transition: all .2s; font-size: .88rem;
  }
  .result-btn:hover { border-color: var(--azul); background: #d6eaf8; }
  .result-btn .icon { font-size: 1.8rem; }
  .result-btn .desc { font-size: .75rem; color: #7f8c8d; font-weight: 400; margin-top: 2px; }

  /* ESTADO */
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: .72rem; font-weight: 700; text-transform: uppercase;
  }
  .badge-ok  { background: #d5f5e3; color: #1e8449; }
  .badge-err { background: #fadbd8; color: #922b21; }
  .badge-na  { background: #eaecee; color: #7f8c8d; }

  /* ESTADO SISTEMA */
  .estado-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px; }
  .estado-item {
    background: var(--gris); border-radius: 8px; padding: 10px 14px;
    font-size: .8rem; display: flex; justify-content: space-between; align-items: center;
  }

  /* PROGRESS BAR */
  .progress-wrap { background: #dde; border-radius: 20px; height: 8px; margin-top: 14px; overflow: hidden; display: none; }
  .progress-wrap.visible { display: block; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, var(--azul), var(--verde)); border-radius: 20px; transition: width .4s; }

  footer { text-align: center; color: #aaa; font-size: .75rem; padding: 30px 0 20px; }
</style>
</head>
<body>

<header>
  <div class="logo">🌹</div>
  <div>
    <h1>GHT — Pronóstico de Producción 2026</h1>
    <p>Pipeline: Alistamiento de datos → Captura 2026 → Modelos KMeans / KNN / ETR / LightGBM</p>
  </div>
</header>

<main>

  <!-- PIPELINE VISUAL -->
  <div class="card">
    <h2>Estado del Pipeline</h2>
    <div class="steps">
      <div class="step" id="step1"><span class="num">①</span>Alistamiento</div>
      <div class="step" id="step2"><span class="num">②</span>Captura 2026</div>
      <div class="step" id="step3"><span class="num">③</span>Modelos ML</div>
      <div class="step" id="step4"><span class="num">④</span>Reporte PDF</div>
    </div>
    <div class="progress-wrap" id="progress-wrap">
      <div class="progress-bar" id="progress-bar" style="width:0%"></div>
    </div>
  </div>

  <!-- FORMULARIO PRINCIPAL -->
  <div class="card">
    <h2>① Archivos de Entrada</h2>
    <div class="form-grid">
      <div class="form-group">
        <label>📄 Archivo df1 — Recepción / Programación / Devoluciones *</label>
        <input type="file" id="file-df1" accept=".csv">
      </div>
      <div class="form-group">
        <label>📄 Archivo df4 — Nacional ejecutado finca *</label>
        <input type="file" id="file-df4" accept=".csv">
      </div>
      <div class="form-group full">
        <label>📄 Archivo GD — Grados día por bloque/año/semana <span style="color:#aaa">(opcional)</span></label>
        <input type="file" id="file-gd" accept=".csv">
      </div>
    </div>
  </div>

  <div class="card">
    <h2>② Selección de Bloques</h2>
    <span class="sel-all" onclick="toggleAll()">Seleccionar / Deseleccionar todos</span>
    <div class="bloques-grid" id="bloques-grid">
      <!-- generado por JS -->
    </div>
  </div>

  <div class="card">
    <h2>③ Ejecutar Pipeline</h2>
    <div class="btn-row">
      <button class="btn btn-primary" id="btn-ejecutar" onclick="ejecutarPipeline()">
        <span>▶</span> Ejecutar Pipeline Completo
      </button>
      <button class="btn btn-outline" onclick="soloGenerarPDF()" id="btn-pdf-solo">
        📄 Solo regenerar PDF
      </button>
      <button class="btn btn-outline" onclick="verificarEstado()">
        🔍 Verificar estado
      </button>
    </div>

    <div id="log-box"></div>
  </div>

  <!-- RESULTADOS -->
  <div class="card" id="resultados">
    <h2>④ Descargas</h2>
    <div class="result-grid">
      <a href="/descargar-pdf/" class="result-btn" target="_blank">
        <span class="icon">📑</span>
        <div>
          <div>Reporte PDF Completo</div>
          <div class="desc">Gráficas históricas + pronósticos + tabla PER por bloque</div>
        </div>
      </a>
      <a href="/descargar-per-csv/" class="result-btn" target="_blank">
        <span class="icon">📊</span>
        <div>
          <div>per_resultados.csv</div>
          <div class="desc">Tabla completa de pronósticos PER 1–N para todos los bloques</div>
        </div>
      </a>
    </div>
  </div>

  <!-- ESTADO SISTEMA -->
  <div class="card">
    <h2>Estado del Sistema</h2>
    <div class="estado-grid" id="estado-grid">
      <div class="estado-item">Cargando... <span class="badge badge-na">—</span></div>
    </div>
  </div>

</main>

<footer>GATT GHT Ingeniería · Modelo M6 · 2026</footer>

<script>
const BLOQUES = ["Bloque_2","Bloque_3","Bloque_4","Bloque_6","Bloque_7",
                 "Bloque_9","Bloque_12","Bloque_13","Bloque_14","Bloque_15"];

// Generar checkboxes de bloques
const grid = document.getElementById('bloques-grid');
BLOQUES.forEach(b => {
  const lbl = document.createElement('label');
  lbl.className = 'bloque-cb';
  lbl.innerHTML = `<input type="checkbox" value="${b}" checked> ${b.replace('Bloque_','B-')}`;
  grid.appendChild(lbl);
});

function toggleAll() {
  const cbs = document.querySelectorAll('#bloques-grid input');
  const allChecked = [...cbs].every(c => c.checked);
  cbs.forEach(c => c.checked = !allChecked);
}

function getBloquesSeleccionados() {
  return [...document.querySelectorAll('#bloques-grid input:checked')].map(c => c.value);
}

function setStep(n, estado) {
  // estado: 'active' | 'done' | 'error'
  for (let i = 1; i <= 4; i++) {
    const el = document.getElementById('step' + i);
    el.classList.remove('active','done','error');
    if (i < n) el.classList.add('done');
    if (i === n) el.classList.add(estado);
  }
}

function setProgress(pct) {
  document.getElementById('progress-wrap').classList.add('visible');
  document.getElementById('progress-bar').style.width = pct + '%';
}

function log(msg, tipo='info') {
  const box = document.getElementById('log-box');
  box.classList.add('visible');
  const line = document.createElement('div');
  line.className = 'log-' + tipo;
  const ts = new Date().toLocaleTimeString('es-CO');
  line.textContent = `[${ts}] ${msg}`;
  box.appendChild(line);
  box.scrollTop = box.scrollHeight;
}

function clearLog() {
  const box = document.getElementById('log-box');
  box.innerHTML = '';
  box.classList.remove('visible');
}

async function ejecutarPipeline() {
  const bloques = getBloquesSeleccionados();
  if (bloques.length === 0) { alert('Selecciona al menos un bloque.'); return; }

  const df1 = document.getElementById('file-df1').files[0];
  const df4 = document.getElementById('file-df4').files[0];
  if (!df1 || !df4) { alert('Los archivos df1 y df4 son obligatorios.'); return; }

  clearLog();
  document.getElementById('resultados').classList.remove('visible');
  const btn = document.getElementById('btn-ejecutar');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Ejecutando...';

  setStep(1, 'active'); setProgress(5);
  log('Iniciando pipeline completo...', 'info');
  log(`Bloques seleccionados: ${bloques.join(', ')}`, 'info');

  const fd = new FormData();
  fd.append('bloques', bloques.join(','));
  fd.append('archivo_df1', df1);
  fd.append('archivo_df4', df4);
  const gd = document.getElementById('file-gd').files[0];
  if (gd) fd.append('archivo_gd', gd);

  try {
    log('Enviando archivos al servidor...', 'info');
    setStep(1, 'active'); setProgress(15);

    const resp = await fetch('/ejecutar-flujo-completo/', { method: 'POST', body: fd });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || resp.statusText);
    }

    setStep(2, 'done'); setProgress(50);
    log('Script 1 (Alistamiento) completado.', 'ok');
    log('Script 2 (Captura 2026) completado.', 'ok');
    setStep(3, 'done'); setProgress(80);
    log('Script 3 (Modelos ML) completado para todos los bloques.', 'ok');
    setStep(4, 'done'); setProgress(100);
    log('PDF generado correctamente.', 'ok');
    log('Pipeline finalizado con éxito.', 'ok');

    document.getElementById('resultados').classList.add('visible');
    document.getElementById('resultados').scrollIntoView({ behavior: 'smooth' });

  } catch(e) {
    setStep(1, 'error');
    log('ERROR: ' + e.message, 'err');
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<span>▶</span> Ejecutar Pipeline Completo';
    verificarEstado();
  }
}

async function soloGenerarPDF() {
  const bloques = getBloquesSeleccionados();
  if (bloques.length === 0) { alert('Selecciona al menos un bloque.'); return; }

  clearLog();
  log('Regenerando PDF con resultados existentes...', 'info');
  const btn = document.getElementById('btn-pdf-solo');
  btn.disabled = true;

  const fd = new FormData();
  fd.append('bloques', bloques.join(','));

  try {
    const resp = await fetch('/generar-pdf/', { method: 'POST', body: fd });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || resp.statusText);
    }
    log('PDF regenerado correctamente.', 'ok');
    document.getElementById('resultados').classList.add('visible');
  } catch(e) {
    log('ERROR: ' + e.message, 'err');
  } finally {
    btn.disabled = false;
  }
}

async function verificarEstado() {
  try {
    const r = await fetch('/estado/');
    const data = await r.json();
    const grid = document.getElementById('estado-grid');
    grid.innerHTML = '';

    const items = {
      'Carpeta resultados':  data.rutas?.PATH_RESULTADOS,
      'Carpeta históricos':  data.rutas?.PATH_RESULTADOS_HIST,
      'per_resultados.csv':  data.rutas?.['per_resultados.csv'],
      'PDF generado':        data.rutas?.PDF_FINAL,
      'Script 1':            data.scripts?.['1) Alistamiento de Datos Temp.py'],
      'Script 2':            data.scripts?.['2) Captura_2026.py'],
      'Script 3':            data.scripts?.['3) KMeans_KNN_ETR_GD_LGBM.py'],
    };

    for (const [k, v] of Object.entries(items)) {
      const div = document.createElement('div');
      div.className = 'estado-item';
      const badge = v === true  ? '<span class="badge badge-ok">OK</span>'
                  : v === false ? '<span class="badge badge-err">NO</span>'
                  :               '<span class="badge badge-na">—</span>';
      div.innerHTML = `<span>${k}</span>${badge}`;
      grid.appendChild(div);
    }
  } catch(e) {
    console.warn('No se pudo verificar estado:', e);
  }
}

// Verificar estado al cargar
window.addEventListener('load', verificarEstado);
</script>
</body>
</html>
"""


# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════
def fmt_num(val, decimales=2, porcentaje=False):
    try:
        if pd.isna(val):
            return ""
        v = float(val)
        if porcentaje:
            v = v * 100 if abs(v) <= 1 else v
            return f"{v:.2f}%"
        return f"{v:,.{decimales}f}".replace(",","X").replace(".",",").replace("X",".")
    except Exception:
        return str(val) if not (isinstance(val, float) and pd.isna(val)) else ""


def get_col(cols_lower, *nombres):
    for n in nombres:
        c = cols_lower.get(n.lower())
        if c:
            return c
    return None


def val_fila(fila, cols_lower, *nombres):
    c = get_col(cols_lower, *nombres)
    if c and c in fila.index:
        v = fila[c]
        return v if not (isinstance(v, float) and pd.isna(v)) else ""
    return ""


# ══════════════════════════════════════════════════════════════
#  GENERADOR DE PDF
# ══════════════════════════════════════════════════════════════
def generar_pdf_final(bloques_procesados: list):
    doc = SimpleDocTemplate(
        PDF_FINAL, pagesize=A4,
        rightMargin=1.5*cm, leftMargin=1.5*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )
    estilos = getSampleStyleSheet()

    E_TITULO = ParagraphStyle("Titulo", parent=estilos["Title"],
        fontSize=18, textColor=colors.HexColor("#1a3a5c"),
        spaceAfter=6, alignment=TA_CENTER)
    E_SUB = ParagraphStyle("Sub", parent=estilos["Normal"],
        fontSize=10, textColor=colors.HexColor("#2e6da4"),
        spaceAfter=4, alignment=TA_CENTER)
    E_BLOQUE = ParagraphStyle("Bloque", parent=estilos["Heading1"],
        fontSize=13, textColor=colors.HexColor("#1a3a5c"),
        backColor=colors.HexColor("#dce9f5"),
        borderPad=5, spaceAfter=8, spaceBefore=10)
    E_SEC = ParagraphStyle("Sec", parent=estilos["Heading3"],
        fontSize=9, textColor=colors.HexColor("#2e6da4"),
        spaceAfter=4, spaceBefore=6)
    E_NOTA = ParagraphStyle("Nota", parent=estilos["Normal"],
        fontSize=8, textColor=colors.grey, spaceAfter=4, alignment=TA_LEFT)

    C = []
    fecha_hoy = datetime.date.today().strftime("%d/%m/%Y")

    # ── PORTADA ──
    C.append(Spacer(1, 1.5*cm))
    C.append(HRFlowable(width="100%", thickness=3, color=colors.HexColor("#1a3a5c")))
    C.append(Spacer(1, 0.4*cm))
    C.append(Paragraph("REPORTE DE PRONÓSTICO DE PRODUCCIÓN", E_TITULO))
    C.append(Paragraph("GATT GHT — Temporada 2026", E_SUB))
    C.append(Spacer(1, 0.3*cm))
    C.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#2e6da4")))
    C.append(Spacer(1, 0.5*cm))

    meta = [
        ["Fecha de generación:", fecha_hoy],
        ["Bloques procesados:", ", ".join(bloques_procesados)],
        ["Total de bloques:", str(len(bloques_procesados))],
        ["Pipeline:", "Alistamiento → Captura 2026 → KMeans/KNN/ETR/LightGBM"],
    ]
    t_meta = Table(meta, colWidths=[5*cm, 12*cm])
    t_meta.setStyle(TableStyle([
        ("FONTNAME",       (0,0),(0,-1), "Helvetica-Bold"),
        ("FONTNAME",       (1,0),(1,-1), "Helvetica"),
        ("FONTSIZE",       (0,0),(-1,-1), 10),
        ("TEXTCOLOR",      (0,0),(0,-1), colors.HexColor("#1a3a5c")),
        ("ROWBACKGROUNDS", (0,0),(-1,-1), [colors.HexColor("#f0f6fc"), colors.white]),
        ("GRID",           (0,0),(-1,-1), 0.3, colors.HexColor("#c0d8f0")),
        ("VALIGN",         (0,0),(-1,-1), "MIDDLE"),
        ("TOPPADDING",     (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",  (0,0),(-1,-1), 5),
    ]))
    C.append(t_meta)
    C.append(Spacer(1, 0.5*cm))
    C.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#c0d8f0")))
    C.append(PageBreak())

    # ── LEER per_resultados.csv ──
    df_per = None
    if os.path.exists(CSV_PER):
        try:
            df_per = pd.read_csv(CSV_PER, sep=";", decimal=",", encoding="utf-8")
            df_per.columns = [c.strip() for c in df_per.columns]
        except Exception as e:
            print(f"[WARN] No se pudo leer per_resultados.csv: {e}")

    # ── SECCIÓN POR BLOQUE ──
    for bloque in bloques_procesados:
        C.append(Paragraph(bloque, E_BLOQUE))
        C.append(Spacer(1, 0.2*cm))

        # Gráfica histórica
        C.append(Paragraph("Comportamiento Histórico (2022–2025)", E_SEC))
        bloque_num = bloque.replace("Bloque_", "").strip()
        imgs_hist = sorted([
            f for f in os.listdir(PATH_RESULTADOS_HIST)
            if bloque_num in f and f.lower().endswith((".png",".jpg",".jpeg"))
        ]) if os.path.exists(PATH_RESULTADOS_HIST) else []

        if imgs_hist:
            try:
                C.append(Image(os.path.join(PATH_RESULTADOS_HIST, imgs_hist[0]),
                               width=16*cm, height=8*cm))
            except Exception as e:
                C.append(Paragraph(f"Error cargando imagen histórica: {e}", E_NOTA))
        else:
            C.append(Paragraph("No se encontró gráfica histórica para este bloque.", E_NOTA))
        C.append(Spacer(1, 0.3*cm))

        # Gráfica pronóstico
        C.append(Paragraph("Pronóstico 2026 hasta PER 6", E_SEC))
        imgs_pron = sorted([
            f for f in os.listdir(PATH_RESULTADOS)
            if bloque in f and "pronostico" in f.lower() and f.lower().endswith((".png",".jpg",".jpeg"))
        ]) if os.path.exists(PATH_RESULTADOS) else []

        if imgs_pron:
            try:
                C.append(Image(os.path.join(PATH_RESULTADOS, imgs_pron[0]),
                               width=16*cm, height=8*cm))
            except Exception as e:
                C.append(Paragraph(f"Error cargando imagen pronóstico: {e}", E_NOTA))
        else:
            C.append(Paragraph("No se encontró gráfica de pronóstico para este bloque.", E_NOTA))
        C.append(Spacer(1, 0.3*cm))

        # Tabla PER
        C.append(Paragraph("Tabla PER — Proyección hasta PER 6", E_SEC))
        if df_per is not None:
            cls = {c.lower(): c for c in df_per.columns}
            col_b = get_col(cls, "BLOQUE", "Bloque")
            col_p = get_col(cls, "PER")

            df_b = df_per[df_per[col_b].astype(str).str.strip() == bloque].copy() if col_b else df_per.copy()
            if col_p:
                df_b[col_p] = pd.to_numeric(df_b[col_p], errors="coerce")
                df_b = df_b[df_b[col_p] <= 6].copy()

            if df_b.empty:
                C.append(Paragraph("No hay datos PER (≤6) para este bloque.", E_NOTA))
            else:
                ENC = ["AÑO","BLOQUE","TEMPORADA","SEMANA","PER","Recepción","%MAPE_CV","GRADOS_DIA"]
                tdata = [ENC]
                for _, fila in df_b.iterrows():
                    tdata.append([
                        str(val_fila(fila, cls, "AÑO","Año")),
                        str(val_fila(fila, cls, "BLOQUE","Bloque")),
                        str(val_fila(fila, cls, "TEMPORADA","Temporada")),
                        fmt_num(val_fila(fila, cls, "SEMANA","Semana"), 0),
                        fmt_num(val_fila(fila, cls, "PER"), 0),
                        fmt_num(val_fila(fila, cls, "Recepción","Recepcion","RECEPCION")),
                        fmt_num(val_fila(fila, cls, "%MAPE_CV","MAPE_CV","MAPE"), porcentaje=True),
                        fmt_num(val_fila(fila, cls, "GRADOS_DIA","Grados_dia")),
                    ])

                cw = [1.5*cm, 2.5*cm, 2.2*cm, 1.8*cm, 1.2*cm, 2.8*cm, 2.2*cm, 2.8*cm]
                tp = Table(tdata, colWidths=cw, repeatRows=1)
                estilo_t = [
                    ("BACKGROUND",    (0,0),(-1,0),  colors.HexColor("#1a3a5c")),
                    ("TEXTCOLOR",     (0,0),(-1,0),  colors.white),
                    ("FONTNAME",      (0,0),(-1,0),  "Helvetica-Bold"),
                    ("FONTSIZE",      (0,0),(-1,-1), 7),
                    ("ALIGN",         (0,0),(-1,-1), "CENTER"),
                    ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
                    ("GRID",          (0,0),(-1,-1), 0.3, colors.HexColor("#c0d8f0")),
                    ("ROWBACKGROUNDS",(0,1),(-1,-1), [colors.HexColor("#f0f6fc"), colors.white]),
                    ("TOPPADDING",    (0,0),(-1,-1), 3),
                    ("BOTTOMPADDING", (0,0),(-1,-1), 3),
                ]
                for i in range(1, len(tdata)):
                    try:
                        if 1 <= int(float(tdata[i][4])) <= 6:
                            estilo_t.append(("TEXTCOLOR",(0,i),(-1,i), colors.HexColor("#c0392b")))
                            estilo_t.append(("FONTNAME", (0,i),(-1,i), "Helvetica-Bold"))
                    except Exception:
                        pass
                tp.setStyle(TableStyle(estilo_t))
                C.append(tp)
        else:
            C.append(Paragraph("No se encontró per_resultados.csv.", E_NOTA))

        C.append(Spacer(1, 0.3*cm))
        C.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#c0d8f0")))
        C.append(PageBreak())

    # ── TABLA COMPLETA FINAL ──
    if df_per is not None and not df_per.empty:
        C.append(Paragraph("Tabla Completa — per_resultados.csv", E_BLOQUE))
        C.append(Paragraph(f"Generado el {fecha_hoy}  |  Total registros: {len(df_per)}", E_NOTA))
        C.append(Spacer(1, 0.3*cm))

        enc_full = list(df_per.columns)
        tdata_full = [enc_full]
        for _, fila in df_per.iterrows():
            row = []
            for cn in enc_full:
                val = fila[cn]
                try:
                    if pd.isna(val):
                        row.append("")
                    elif cn in ["%MAPE_CV","MAPE_CV","MAPE"]:
                        v = float(val)
                        v = v*100 if abs(v) <= 1 else v
                        row.append(f"{v:.2f}%")
                    elif cn in ["Recepción","Recepcion","RECEPCION"]:
                        row.append(f"{float(val):,.2f}".replace(",","X").replace(".",",").replace("X","."))
                    elif cn in ["GRADOS_DIA","Grados_dia"]:
                        row.append(f"{float(val):.2f}")
                    else:
                        row.append(str(val))
                except Exception:
                    row.append(str(val) if not (isinstance(val, float) and pd.isna(val)) else "")
            tdata_full.append(row)

        n = len(enc_full)
        tf = Table(tdata_full, colWidths=[17*cm/n]*n, repeatRows=1)
        tf.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0),  colors.HexColor("#1a3a5c")),
            ("TEXTCOLOR",     (0,0),(-1,0),  colors.white),
            ("FONTNAME",      (0,0),(-1,0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1), 6.5),
            ("ALIGN",         (0,0),(-1,-1), "CENTER"),
            ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
            ("GRID",          (0,0),(-1,-1), 0.3, colors.HexColor("#c0d8f0")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1), [colors.HexColor("#f0f6fc"), colors.white]),
            ("TOPPADDING",    (0,0),(-1,-1), 2),
            ("BOTTOMPADDING", (0,0),(-1,-1), 2),
        ]))
        C.append(tf)

    doc.build(C)
    print(f"[OK] PDF generado: {PDF_FINAL}")


# ══════════════════════════════════════════════════════════════
#  ENDPOINTS
# ══════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def frontend():
    return HTMLResponse(content=HTML_UI)


@app.post("/ejecutar-flujo-completo/")
async def ejecutar_flujo_completo(
    bloques:     str        = Form(...),
    archivo_df1: UploadFile = File(...),
    archivo_df4: UploadFile = File(...),
    archivo_gd:  UploadFile = File(None),
):
    log = []
    try:
        # Guardar archivos
        with open(PATH_DF1, "wb") as f: shutil.copyfileobj(archivo_df1.file, f)
        with open(PATH_DF4, "wb") as f: shutil.copyfileobj(archivo_df4.file, f)
        if archivo_gd and archivo_gd.filename:
            with open(PATH_GD, "wb") as f: shutil.copyfileobj(archivo_gd.file, f)
            log.append("Archivo GD guardado.")

        # Script 1
        log.append("Ejecutando Script 1 — Alistamiento...")
        r1 = subprocess.run([sys.executable, SCRIPT_1], capture_output=True, text=True, cwd=SCRIPT_DIR)
        if r1.returncode != 0:
            raise RuntimeError(f"Script 1 falló:\n{r1.stderr[-2000:]}")
        log.append("Script 1 OK.")

        # Script 2
        log.append("Ejecutando Script 2 — Captura 2026...")
        r2 = subprocess.run([sys.executable, SCRIPT_2], capture_output=True, text=True, cwd=SCRIPT_DIR)
        if r2.returncode != 0:
            raise RuntimeError(f"Script 2 falló:\n{r2.stderr[-2000:]}")
        log.append("Script 2 OK.")

        # Script 3 por bloque
        lista_bloques = [b.strip() for b in bloques.split(",") if b.strip()]
        for bloque in lista_bloques:
            log.append(f"Ejecutando Script 3 — {bloque}...")
            r3 = subprocess.run(
                [sys.executable, SCRIPT_3, bloque],
                capture_output=True, text=True, cwd=SCRIPT_DIR
            )
            if r3.returncode != 0:
                raise RuntimeError(f"Script 3 ({bloque}) falló:\n{r3.stderr[-2000:]}")
            log.append(f"{bloque} OK.")

        # PDF
        log.append("Generando PDF...")
        generar_pdf_final(lista_bloques)
        log.append("PDF generado.")

        print("\n".join(log))
        return JSONResponse({"ok": True, "log": log})

    except Exception as e:
        print("\n".join(log))
        print(f"[ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e) + "\n\nLog:\n" + "\n".join(log))


@app.post("/generar-pdf/")
async def solo_generar_pdf(bloques: str = Form(...)):
    try:
        lista_bloques = [b.strip() for b in bloques.split(",") if b.strip()]
        generar_pdf_final(lista_bloques)
        return JSONResponse({"ok": True})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/descargar-pdf/")
async def descargar_pdf():
    if not os.path.exists(PDF_FINAL):
        raise HTTPException(status_code=404, detail="PDF no encontrado. Ejecute el pipeline primero.")
    return FileResponse(
        PDF_FINAL, media_type="application/pdf",
        filename=f"Reporte_GATT_2026_{datetime.date.today().strftime('%Y%m%d')}.pdf"
    )


@app.get("/descargar-per-csv/")
async def descargar_per_csv():
    if not os.path.exists(CSV_PER):
        raise HTTPException(status_code=404, detail="per_resultados.csv no encontrado. Ejecute el pipeline primero.")
    return FileResponse(
        CSV_PER, media_type="text/csv",
        filename=f"per_resultados_{datetime.date.today().strftime('%Y%m%d')}.csv"
    )


@app.get("/estado/")
async def estado():
    return JSONResponse({
        "estado": "OK",
        "timestamp": datetime.datetime.now().isoformat(),
        "rutas": {
            "PATH_RESULTADOS":      os.path.exists(PATH_RESULTADOS),
            "PATH_RESULTADOS_HIST": os.path.exists(PATH_RESULTADOS_HIST),
            "per_resultados.csv":   os.path.exists(CSV_PER),
            "PDF_FINAL":            os.path.exists(PDF_FINAL),
        },
        "scripts": {
            "1) Alistamiento de Datos Temp.py": os.path.exists(SCRIPT_1),
            "2) Captura_2026.py":               os.path.exists(SCRIPT_2),
            "3) KMeans_KNN_ETR_GD_LGBM.py":    os.path.exists(SCRIPT_3),
        },
    })


# ══════════════════════════════════════════════════════════════
#  PUNTO DE ENTRADA — compatible con Spyder
# ══════════════════════════════════════════════════════════════
def _puerto_libre(puerto: int) -> bool:
    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", puerto)) != 0


def _iniciar_servidor():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    config = uvicorn.Config(app, host="0.0.0.0", port=8000, reload=False, log_level="info")
    server = uvicorn.Server(config)
    loop.run_until_complete(server.serve())


if __name__ == "__main__":
    print("=" * 60)
    print("  GHT — API Pronóstico de Producción 2026")
    print("=" * 60)
    print("  Frontend   : http://localhost:8000/")
    print("  Swagger UI : http://localhost:8000/docs")
    print("  Estado     : http://localhost:8000/estado/")
    print("=" * 60)

    if not _puerto_libre(8000):
        print("  Puerto 8000 ya en uso — servidor ya corriendo.")
        print("  Abre http://ghtapi:8000/ en tu navegador.")
    else:
        print("  Iniciando servidor... (reinicia el kernel para detener)")
        hilo = threading.Thread(target=_iniciar_servidor, daemon=True)
        hilo.start()
        hilo.join()