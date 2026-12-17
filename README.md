# osap-omr

Pipeline OMR (*Optical Music Recognition*) híbrido para **OpenMusicRepository** y **Chorus**.

## Arquitectura

1. **Preprocesado (`preprocess.py`):**
   - Renderiza páginas PDF a 300 DPI con `PyMuPDF`.
   - Enderezado automático de páginas escaneadas (`deskew_score_image`).
   - Normalización de contraste para mejorar detección de cabezas de nota, plicas y alteraciones.
2. **Segmentación geométrica (`layout.py`):**
   - Detecta pentagramas reales (descartando portadas y facsímiles en miniatura) y los agrupa en sistemas mediante la barra vertical del margen izquierdo.
   - Recorta cada pentagrama con márgenes seguros para evitar confusión entre voces vecinas.
3. **Motor OMR enchufable (`engines.py`):**
   - `homr` (modelo neuronal Vision Transformer en ONNX, con caché por pentagrama).
   - `audiveris` (opcional si está instalado en el sistema).
4. **OCR de letra coral (`lyrics.py`):**
   - Extrae sílabas bajo cada pentagrama vocal con `rapidocr-onnxruntime`, filtrando dinámicas y números de compás.
   - Alinea sílabas a notas cantables con programación dinámica monótona y espaciado óptico (`dur ** 0.5`), omitiendo silencios y notas ligadas.
5. **Ensamblado multipágina y consenso (`assembler.py`):**
   - Alinea voces aunque varíe el número de pentagramas por sistema (p. ej. piano solo → SATB + piano).
   - Consenso automático de armadura (`KeySignature`), compás (`TimeSignature`) y clave por voz (`Clef`).
6. **Auditoría musical (`postprocess.py`):**
   - Comprueba la exactitud rítmica compás a compás y detecta saltos melódicos extremos con `music21`.
   - Genera `audit_report.json` con resumen de consenso y lista de compases a revisar.

## Uso rápido

```powershell
cd d:\Proyectos\AI_OSAP\osap-omr
.\.venv\Scripts\osap-omr.exe convert samples\partitura.pdf --out output\prueba --pages 1-3
```

Opciones útiles: `--key G` (forzar armadura), `--no-lyrics` (desactivar OCR de letra), `--whole-page` (sin segmentar).

> **Aviso de derechos:** las carpetas `samples/` y `output/` están excluidas en `.gitignore`. Nunca subas partituras con copyright a git ni al catálogo público sin autorización.
