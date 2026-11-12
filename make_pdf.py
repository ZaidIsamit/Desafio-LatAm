"""Convierte REPORTE_TECNICO.md en REPORTE_TECNICO.pdf (HTML con estilo + Edge headless)."""
import base64
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
md = (ROOT / "REPORTE_TECNICO.md").read_text(encoding="utf-8")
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
    data = base64.b64encode((ROOT / src).read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'


html = re.sub(r'src="(figures/[^"]+)"', inline, html)
css = """
@page { size: A4; margin: 16mm 15mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.2pt; line-height: 1.45; color: #1b1b1a; }
h1 { font-size: 19pt; color: #0d366b; margin: 0 0 6px; border-bottom: 3px solid #2a78d6; padding-bottom: 6px; }
h2 { font-size: 13pt; color: #184f95; margin: 18px 0 6px; break-after: avoid; }
p, li { margin: 4px 0; }
table { border-collapse: collapse; margin: 8px 0; width: 100%; font-size: 9.2pt; break-inside: avoid; }
th { background: #eaf2fd; color: #0d366b; text-align: left; }
th, td { border: 1px solid #d9d8d3; padding: 4px 7px; }
tr:nth-child(even) td { background: #fafaf8; }
img { max-width: 88%; display: block; margin: 8px auto; break-inside: avoid; }
code { background: #f1f0ec; padding: 0 3px; border-radius: 3px; font-size: 9pt; }
strong { color: #0b0b0b; }
"""
doc = f'<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Reporte técnico LSC5</title><style>{css}</style></head><body>{html}</body></html>'
out_html = ROOT / "REPORTE_TECNICO.html"
out_html.write_text(doc, encoding="utf-8")
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
pdf = ROOT / "REPORTE_TECNICO.pdf"
subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", out_html.as_uri()],
               check=True, timeout=120)
print("PDF:", pdf, pdf.stat().st_size // 1024, "KB")
