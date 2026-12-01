"""Document-only text/bounds check and external page renders; no learner imports.

Requires pdfplumber, Pillow and pdftoppm. Visual inspection remains a human task.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import pdfplumber
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / 'output/pdf/modular_continual_learning_manuscript.pdf'
CACHE = ROOT.parents[2] / '.gause-stage9b-cache/qa'
CACHE.mkdir(parents=True, exist_ok=True)
pages = []
with pdfplumber.open(PDF) as document:
    for number, page in enumerate(document.pages, 1):
        text = page.extract_text() or ''
        outside = [c['text'] for c in page.chars
                   if c['x0'] < -1 or c['x1'] > page.width + 1
                   or c['top'] < -1 or c['bottom'] > page.height + 1]
        assert text and not outside, (number, outside)
        (CACHE / f'page-{number:02d}.txt').write_text(text)
        pages.append(dict(page=number, characters=len(text), outside_page=outside,
                          first_lines=text.splitlines()[:3]))
subprocess.run(['pdftoppm', '-r', '110', '-png', str(PDF), str(CACHE / 'page')], check=True)
# Use the current PDF's page count, never stale renders from an earlier build.
for start in range(1, len(pages) + 1, 2):
    images = [Image.open(CACHE / f'page-{n:02d}.png').convert('RGB')
              for n in range(start, min(start + 2, len(pages) + 1))]
    width = sum(im.width + 15 for im in images) + 10
    height = max(im.height for im in images) + 35
    sheet = Image.new('RGB', (width, height), '#c8c8c8')
    draw = ImageDraw.Draw(sheet)
    x = 10
    for number, im in zip(range(start, start + len(images)), images):
        draw.text((x + 10, 4), f'Page {number}', fill='black')
        sheet.paste(im, (x, 25))
        x += im.width + 15
    sheet.save(CACHE / f'sheet-{(start + 1)//2:02d}.jpg', quality=90)
result = dict(pdf_sha256=hashlib.sha256(PDF.read_bytes()).hexdigest(),
              page_count=len(pages), pages=pages,
              note='Text/bounds checks complement visual review; they do not replace it.')
(ROOT / 'verification/pdf_text_checks.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'pages'}))
