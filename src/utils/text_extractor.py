import pdfplumber
from docx import Document as DocxDocument

def extract_text_from_file(filepath):
    try:
        if filepath.endswith('.pdf'):
            with pdfplumber.open(filepath) as pdf:
                text = "\n".join([page.extract_text() or "" for page in pdf.pages])
                return text.strip()
        elif filepath.endswith('.docx'):
            doc = DocxDocument(filepath)
            text = "\n".join([p.text for p in doc.paragraphs])
            return text.strip()
        elif filepath.endswith('.txt'):
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read().strip()
        return None
    except Exception as e:
        print(f"Text extraction error: {e}")
        return None