"""Convierte documentos/REPORTE_TECNICO.md en entregables/REPORTE_TECNICO.pdf (HTML con estilo + Edge headless)."""
import base64
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
DOC = ROOT / "documentos"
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
md = "\n".join(lines)
html = markdown.markdown(md, extensions=["tables", "sane_lists"])


def inline(m):
    src = m.group(1)
    data = base64.b64encode((DOC / src).read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'


html = re.sub(r"<p>\s*<img[^>]*>\s*</p>", "", html)  # formato formal: sin figuras
html = re.sub(r'src="(figuras/[^"]+)"', inline, html)
# Formato formal: todo en negro, sin color ni adornos, texto justificado y títulos centrados.
css = """
@page { size: A4; margin: 25mm 25mm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 12pt; line-height: 1.5; color: #000; background: #fff; }
h1 { font-size: 15pt; font-weight: bold; text-align: center; margin: 0 0 4px; }
h2 { font-size: 12.5pt; font-weight: bold; text-align: center; margin: 20px 0 8px; break-after: avoid; }
h3 { font-size: 12pt; font-weight: bold; text-align: center; margin: 14px 0 6px; break-after: avoid; }
p { margin: 0 0 9px; text-align: justify; text-indent: 0; }
p.centro { text-align: center; }
table { border-collapse: collapse; margin: 10px auto 12px; font-size: 11pt; break-inside: avoid; }
th, td { border: 1px solid #000; padding: 3px 8px; color: #000; background: #fff; text-align: left; font-weight: normal; }
th { font-weight: bold; }
code { font-family: 'Courier New', monospace; font-size: 10.5pt; color: #000; background: none; }
strong, em { color: #000; }
a { color: #000; text-decoration: none; }
"""
doc = f'<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Reporte técnico LSC5</title><style>{css}</style></head><body>{html}</body></html>'
out_html = DOC / "REPORTE_TECNICO.html"
out_html.write_text(doc, encoding="utf-8")
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
pdf = ROOT / "entregables" / "REPORTE_TECNICO.pdf"
subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", out_html.as_uri()],
               check=True, timeout=120)
print("PDF:", pdf, pdf.stat().st_size // 1024, "KB")
