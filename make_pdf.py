"""Convierte documentos/REPORTE_TECNICO.md en entregables/REPORTE_TECNICO.pdf (HTML con estilo + Edge headless).

Formato formal: portada exclusiva, páginas numeradas (salvo la portada), texto en negro y justificado,
títulos centrados.
"""
import base64
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
DOC = ROOT / "documentos"
OUT_HTML = DOC / "REPORTE_TECNICO.html"
PDF = ROOT / "entregables" / "REPORTE_TECNICO.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

md = (DOC / "REPORTE_TECNICO.md").read_text(encoding="utf-8")
# Python-Markdown exige una línea en blanco antes de cada lista o tabla
lines, prev = [], ""
for line in md.splitlines():
    is_item = bool(re.match(r"\s*([-*]|\d+\.)\s", line)) or line.lstrip().startswith("|")
    prev_item = bool(re.match(r"\s*([-*]|\d+\.)\s", prev)) or prev.lstrip().startswith("|")
    if is_item and prev.strip() and not prev_item:
        lines.append("")
    lines.append(line)
    prev = line
body = markdown.markdown("\n".join(lines), extensions=["tables", "sane_lists", "md_in_html"])


def inline(m):
    """Incrusta una imagen local (relativa a documentos/) para que el PDF sea autocontenido."""
    src = m.group(1)
    mime = "image/jpeg" if src.lower().endswith((".jpg", ".jpeg")) else "image/png"
    data = base64.b64encode((DOC / src).read_bytes()).decode()
    return f'src="data:{mime};base64,{data}"'


body = re.sub(r"<p>\s*<img[^>]*>\s*</p>", "", body)  # formato formal: sin figuras en el cuerpo
body = re.sub(r'src="([^":]+\.(?:png|jpe?g))"', inline, body)

css = """
@page { size: A4; margin: 25mm 25mm 22mm;
        @bottom-center { content: counter(page); font-family: 'Times New Roman', Times, serif; font-size: 11pt; } }
@page :first { @bottom-center { content: none; } }
body { font-family: 'Times New Roman', Times, serif; font-size: 12pt; line-height: 1.5; color: #000; background: #fff; }
h2 { font-size: 12.5pt; font-weight: bold; text-align: center; margin: 20px 0 8px; break-after: avoid; }
h3 { font-size: 12pt; font-weight: bold; text-align: center; margin: 14px 0 6px; break-after: avoid; }
p { margin: 0 0 9px; text-align: justify; text-indent: 0; }
p.centro { text-align: center; }
p.tabla { text-align: center; font-size: 11pt; margin: 14px 0 4px; break-after: avoid; }
table { border-collapse: collapse; margin: 4px auto 14px; font-size: 11pt; break-inside: avoid; }
th, td { border: 1px solid #000; padding: 3px 8px; color: #000; background: #fff; text-align: left; font-weight: normal; }
th { font-weight: bold; }
a { color: #000; text-decoration: none; }
/* Portada: página exclusiva (logo, título y datos) */
.portada { height: 245mm; display: flex; flex-direction: column; align-items: center;
           justify-content: space-between; text-align: center; break-after: page; }
.portada .logo { width: 62mm; margin-top: 6mm; }
.portada .bloque-titulo { padding: 0 6mm; }
.portada .titulo { font-size: 22pt; font-weight: bold; line-height: 1.3; margin-bottom: 14mm; }
.portada .subtitulo { font-size: 15pt; margin-bottom: 4mm; }
.portada .datos { font-size: 13pt; line-height: 1.7; margin-bottom: 8mm; }
"""


doc = (f'<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Informe técnico LSC5</title>'
       f"<style>{css}</style></head><body>{body}</body></html>")
OUT_HTML.write_text(doc, encoding="utf-8")
subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={PDF}",
                OUT_HTML.as_uri()], check=True, timeout=120)
print("PDF:", PDF, PDF.stat().st_size // 1024, "KB")