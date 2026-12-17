# osap-omr

Pipeline OMR (*Optical Music Recognition*) híbrido para **OpenMusicRepository** y **Chorus**.

## Arquitectura (3 capas)

1. **Preprocesado (`preprocess.py`):**
   - Renderiza páginas PDF a 300 DPI con `PyMuPDF` (`fitz`).
   - Detecta automáticamente si una página contiene pentagramas (saltándose portadas y páginas de texto).
   - Limpia contraste/fondo para mejorar la detección de cabezas de nota, plicas y alteraciones.
2. **Motor OMR enchufable (`engines.py`):**
   - `homr` (modelo neuronal Vision Transformer en ONNX, Python puro).
   - `audiveris` (opcional si está instalado en el sistema).
3. **Auditoría y post-procesado musical (`postprocess.py`):**
   - Analiza el MusicXML generado con `music21`.
   - Comprueba la duración exacta de cada compás frente a la indicación de compás (`time_signature`).
   - Detecta saltos melódicos sospechosos (>12 semitonos en voces) y marcas de baja confianza.
   - Genera un informe JSON con la confianza global y la lista exacta de compases a revisar.

## Uso rápido

```powershell
cd d:\Proyectos\AI_OSAP\osap-omr
.\.venv\Scripts\python -m osap_omr.cli convert samples\partitura.pdf --out output\prueba --pages 1
```

> **Aviso de derechos:** las carpetas `samples/` y `output/` están excluidas en `.gitignore`. Nunca subas partituras con copyright a git ni al catálogo público sin autorización.
