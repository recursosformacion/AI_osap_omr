# OSAP OMR — OpenMusicRepository

Pipeline y microservicio de **Reconocimiento Óptico Musical (PDF → MusicXML)** y **adaptación automática de partituras** para el ecosistema **OpenMusicRepository (OSAP)** y **Chorus**.

- **Web en producción:** https://app.openmusicrepository.com/convertir-pdf
- **Manual de usuario:** https://app.openmusicrepository.com/manual-omr.html
- **Repositorio:** https://github.com/recursosformacion/AI_osap_omr
- **Ecosistema OSAP:** https://openmusicrepository.com

## Qué hace este repositorio

`osap-omr` transforma partituras en PDF (escaneadas o digitales) en ficheros **MusicXML** editables con letra coral, verificación óptica compás a compás y adaptación automática a 10 formaciones musicales (coro, cámara, orquesta y piano).

### Pipeline OMR (`convert`)
1. **Preprocesado (`preprocess.py`):** renderizado a 300 DPI con `PyMuPDF`, enderezado automático (`deskew_score_image`) y normalización de contraste.
2. **Segmentación geométrica (`layout.py`):** detección de pentagramas reales (filtrando portadas y facsímiles en miniatura), agrupación en sistemas y recorte seguro por pentagrama.
3. **Motor OMR (`engines.py`):** ejecución en proceso de `homr` (Vision Transformer ONNX) con caché por pentagrama (y soporte opcional para `audiveris`).
4. **Metadatos y OCR de letra coral (`metadata_ocr.py`, `lyrics.py`):** extracción de título, subtítulo y compositor de cabecera, más sílabas por compás bajo cada voz con `rapidocr-onnxruntime`, conservando elisiones (`‿`) y alineación monótona sobre notas cantables.
5. **Ensamblado multipágina y reglas musicales (`assembler.py`, `music_rules.py`):**
   - Alineación de voces aunque cambie el número de pentagramas entre sistemas (ej. introducción de piano → SATB + piano).
   - Consenso de armadura (con soporte de cambios por movimiento), compás, claves (`Sol`, `Sol 8vb`, `Do`, `Fa`) y compás de anacrusa (`0`).
   - Corrección automática de silencios fantasma en compases desbordados, tuplets mal escalados, separación polifónica y restauración de notas perdidas en frases homofónicas repetidas.
6. **Comparador óptico portátil (`visual_verify.py`):** renderizado del MusicXML generado con `verovio` + `resvg-py` (sin dependencia de MuseScore de escritorio) y comparación compás a compás mediante 1D DTW + perfil vertical (`visual_diff.html`).
7. **Auditoría (`postprocess.py`):** exactitud rítmica por compás y detección de saltos melódicos extremos (`audit_report.json`).

### Adaptador multi-formación y transposición (`arranger.py`, `arrange_satb.py`)
Adapta cualquier MusicXML (recién convertido o subido por el usuario) a **10 formaciones** con claves idiomáticas, tesituras reales e instrumentos MIDI, más transposición opcional (`-12..+12` semitonos):

- **Coro:** `satb` (a cappella), `satb_accomp` (SATB + acompañamiento), `ssa` (voces blancas/femeninas), `ttbb` (voces graves/masculinas).
- **Cámara:** `string_quartet` (Violín I/II, Viola en Do 3ª, Violonchelo), `woodwind_quintet` (Flauta, Oboe, Clarinete, Trompa, Fagot), `brass_quintet` (Trompeta I/II, Trompa, Trombón, Tuba).
- **Orquesta:** `string_orchestra` (5 partes con Contrabajo), `chamber_orchestra` (10 partes: maderas, trompa y cuerdas).
- **Teclado:** `piano_reduction` (Mano derecha + Mano izquierda).

### Microservicio HTTP (`server.py`)
Cola asíncrona secuencial (1 worker para no saturar CPU en producción) consumida por `osap-api` en `127.0.0.1:8010`:
- `GET /v1/health`
- `POST /v1/jobs`, `GET /v1/jobs/{job_id}`, `GET /v1/jobs/{job_id}/musicxml`, `GET /v1/jobs/{job_id}/visual-diff`
- `GET /v1/arrange/presets`, `POST /v1/arrange`, `POST /v1/arrange/satb`

## Uso rápido (CLI y desarrollo)

```powershell
cd d:\Proyectos\AI_OSAP\osap-omr
.\.venv\Scripts\python.exe -m osap_omr.cli convert samples\partitura.pdf --out output\prueba --pages 1-3
.\.venv\Scripts\python.exe -m osap_omr.cli arrange output\prueba\partitura_assembled.musicxml --out output\prueba\satb.musicxml --preset satb --transpose -2
.\.venv\Scripts\python.exe -m osap_omr.cli serve --host 127.0.0.1 --port 8010
```

### Tests y calidad
```powershell
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m pytest -q
```

> **Aviso de derechos:** las carpetas `samples/` y `output/` están excluidas en `.gitignore`. Nunca subas partituras con copyright a git ni al catálogo público sin autorización.

## Financiación y apoyo al proyecto

`osap-omr` forma parte del ecosistema abierto **OpenMusicRepository (OSAP)**, mantenido de forma independiente para ofrecer acceso libre a partituras, herramientas de estudio coral/orquestal y preservación del patrimonio musical.

- **Apoyo y membresías:** https://app.openmusicrepository.com/support
- **Manifiesto de financiación (Funding JSON v1.1.0):** [funding.json](funding.json)
- **Patrocinio en GitHub:** [.github/FUNDING.yml](.github/FUNDING.yml)

## Licencia

Este proyecto se distribuye bajo licencia **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**. Consulta [LICENSE](LICENSE) para más detalles.
