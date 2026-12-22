# Banco de pruebas OMR — `benchmarks/corpus/`

Coloca aquí tus partituras de referencia emparejadas por **mismo nombre de fichero, distinta extensión**:

```text
benchmarks/corpus/
  jovenivola.pdf
  jovenivola.musicxml      # (también admite .mxl o .xml)
  abril74.pdf
  abril74.mxl
  canco_verge.pdf          # incluso sin .musicxml mide ritmo, Diff óptico, sospechosos y tiempo
```

> Los ficheros `.pdf`, `.musicxml`, `.mxl` y `.xml` de esta carpeta están ignorados en `.gitignore` para no subir nunca partituras con derechos al repositorio.

## Cómo ejecutar el banco de pruebas

```powershell
# Desde D:\Proyectos\AI_OSAP\osap-omr
.venv\Scripts\python.exe scripts\benchmark_omr.py

# Guardar los resultados actuales como línea base (baseline) para futuras comparaciones
.venv\Scripts\python.exe scripts\benchmark_omr.py --set-baseline

# Probar solo una obra concreta
.venv\Scripts\python.exe scripts\benchmark_omr.py --only abril74

# Incluir también Estudio Profundo (Fase 2)
.venv\Scripts\python.exe scripts\benchmark_omr.py --deep-study
```

Los informes se guardan en `benchmarks/results/latest_report.md` (tabla lista para revisar o publicar en el blog) y `benchmarks/results/run_YYYYMMDD_HHMMSS.json`.
