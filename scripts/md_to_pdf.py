"""Convert a Markdown file to a styled PDF using markdown + xhtml2pdf."""

import sys
import markdown
from xhtml2pdf import pisa

CSS = """
@page {
    size: A4;
    margin: 2cm 2.5cm;
}
body {
    font-family: Helvetica, Arial, sans-serif;
    font-size: 11pt;
    line-height: 1.55;
    color: #1a1a1a;
}
h1 {
    font-size: 22pt; color: #0f172a; border-bottom: 3px solid #3b82f6;
    padding-bottom: 8px; margin-top: 30px;
}
h2 {
    font-size: 16pt; color: #1e293b; border-bottom: 1px solid #cbd5e1;
    padding-bottom: 5px; margin-top: 28px;
}
h3 { font-size: 13pt; color: #334155; margin-top: 20px; }
h4 { font-size: 11pt; color: #475569; }
table {
    border-collapse: collapse; width: 100%; margin: 12px 0;
    font-size: 9pt;
}
th {
    background-color: #1e293b; color: white; padding: 7px 10px;
    text-align: left; font-weight: bold;
}
td { padding: 6px 10px; border-bottom: 1px solid #e2e8f0; }
tr { background-color: #ffffff; }
code {
    background-color: #f1f5f9; padding: 1px 5px;
    font-size: 9pt; font-family: Courier, monospace;
}
pre {
    background-color: #1e293b; color: #e2e8f0; padding: 14px 16px;
    font-size: 8pt; line-height: 1.5;
    font-family: Courier, monospace;
    -pdf-keep-with-next: true;
}
pre code { background-color: transparent; color: inherit; padding: 0; }
blockquote {
    border-left: 4px solid #3b82f6; margin: 12px 0; padding: 8px 16px;
    background-color: #eff6ff; color: #1e40af;
}
a { color: #2563eb; text-decoration: none; }
strong { color: #0f172a; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 24px 0; }
ul, ol { padding-left: 22px; margin-left: 0; }
li { margin-bottom: 3px; }
"""


def convert(md_path: str, pdf_path: str) -> None:
    with open(md_path, encoding="utf-8") as f:
        md_text = f.read()

    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "toc", "nl2br"],
    )

    full_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{CSS}</style></head>
<body>{html_body}</body></html>"""

    with open(pdf_path, "wb") as out:
        status = pisa.CreatePDF(full_html, dest=out)

    if status.err:
        print(f"Error generating PDF: {status.err}")
        sys.exit(1)

    print(f"PDF saved to: {pdf_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python md_to_pdf.py <input.md> <output.pdf>")
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2])
