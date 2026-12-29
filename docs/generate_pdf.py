import os
import subprocess
from pathlib import Path
import markdown

MD_PATH = Path(__file__).parent / "PROJECT_DOCUMENTATION.md"
HTML_PATH = Path(__file__).parent / "PROJECT_DOCUMENTATION.html"
PDF_PATH = Path(__file__).parent / "PROJECT_DOCUMENTATION.pdf"

EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS_STYLES = """
@page {
    size: A4;
    margin: 20mm 15mm 20mm 15mm;
}
body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    line-height: 1.6;
    font-size: 13px;
    padding: 0;
    margin: 0;
}
h1 {
    color: #0f172a;
    font-size: 24px;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 8px;
    margin-top: 0;
}
h2 {
    color: #1e3a8a;
    font-size: 18px;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 6px;
    margin-top: 24px;
}
h3 {
    color: #1d4ed8;
    font-size: 15px;
    margin-top: 18px;
}
pre {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 12px;
    font-size: 11px;
    font-family: "Consolas", "Courier New", monospace;
    overflow-x: auto;
    page-break-inside: avoid;
}
code {
    background-color: #f1f5f9;
    padding: 2px 5px;
    border-radius: 4px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 12px;
    color: #0f172a;
}
pre code {
    background-color: transparent;
    padding: 0;
    color: inherit;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 16px 0;
    page-break-inside: avoid;
}
th, td {
    border: 1px solid #cbd5e1;
    padding: 8px 10px;
    text-align: left;
    font-size: 12px;
}
th {
    background-color: #f1f5f9;
    color: #0f172a;
    font-weight: 600;
}
tr:nth-child(even) {
    background-color: #f8fafc;
}
blockquote {
    border-left: 4px solid #3b82f6;
    margin: 12px 0;
    padding: 8px 16px;
    background-color: #eff6ff;
    color: #1e40af;
    border-radius: 0 4px 4px 0;
}
ul, ol {
    padding-left: 20px;
}
li {
    margin-bottom: 4px;
}
hr {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 24px 0;
}
"""

def generate_pdf():
    print(f"Reading {MD_PATH}...")
    with open(MD_PATH, "r", encoding="utf-8") as f:
        md_text = f.read()

    # Convert markdown to html with tables, code fences, etc.
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "nl2br", "sane_lists"]
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Deep Learning Skin Disease Detection Documentation</title>
<style>
{CSS_STYLES}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(full_html)
    print(f"Generated HTML at {HTML_PATH}")

    # Call Edge headless to print to PDF
    cmd = [
        EDGE_PATH,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        str(HTML_PATH)
    ]
    print(f"Converting HTML to PDF via Microsoft Edge headless...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if PDF_PATH.exists() and PDF_PATH.stat().st_size > 0:
        print(f"\nPDF generated successfully!")
        print(f"Path: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")
    else:
        print(f"Failed to generate PDF. Edge stderr: {result.stderr}")

if __name__ == "__main__":
    generate_pdf()
