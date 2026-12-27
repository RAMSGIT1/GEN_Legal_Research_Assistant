"""Load uploaded files in memory; preserve page and source metadata."""
from io import BytesIO
from pathlib import Path
from bs4 import BeautifulSoup
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_document(name: str, data: bytes) -> list[Document]:
    ext = Path(name).suffix.lower()
    if ext == '.pdf':
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(''):
            raise ValueError(f'{name}: password-protected PDFs are not supported')
        pages = [(i, p.extract_text() or '') for i, p in enumerate(reader.pages, 1)]
    elif ext in {'.txt', '.html', '.htm'}:
        text = data.decode('utf-8-sig', errors='replace')
        if ext != '.txt':
            soup = BeautifulSoup(text, 'html.parser')
            for tag in soup(['script', 'style', 'nav']):
                tag.decompose()
            text = soup.get_text('\n', strip=True)
        pages = [(None, text)]
    else:
        raise ValueError(f'Unsupported file: {name}')
    return [Document(page_content=t.strip(), metadata={'source': name, 'page': page})
            for page, t in pages if t.strip()]


def chunk_documents(documents, size=1000, overlap=150):
    if size <= overlap or overlap < 0:
        raise ValueError('Chunk size must exceed overlap, and overlap must be nonnegative.')
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
        separators=['\n\n', '\n', '. ', ' ', ''])
    chunks = splitter.split_documents(documents)
    for i, doc in enumerate(chunks, 1):
        doc.metadata['chunk_id'] = i
    return chunks
