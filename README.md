# GEN-04 — Legal Document Research Assistant

A Python, LangChain and Streamlit RAG application for research over uploaded legal documents. Answers cite retrieved passages; verify all answers against the original documents. Not legal advice.

## Providers

| Provider | Chat | Embeddings |
|---|---|---|
| OpenAI | Yes | Yes |
| Gemini | Yes | Yes |
| Groq | Yes | No native integration |
| Ollama | Local server | Local server |
| Hugging Face | Hosted Inference Providers | Hosted feature extraction |
| Sentence Transformers | — | Local (default) |

Chat and embedding providers are independent. If the same provider is selected, the key is reused. Otherwise enter a separate embedding key. Ollama uses a server URL, not a key. Model discovery is provider-specific and best effort: not every listed model is compatible with chat or embeddings. Ollama lists installed models for both; select a model appropriate to the task. Hugging Face discovery is limited to 200 advertised hosted models; availability and permissions vary. Hosted embedding models must return pooled vectors. API access and billing depend on your account.

## Run (Windows PowerShell, Python 3.11)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux activate with `source .venv/bin/activate`. If PowerShell blocks activation, use `.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.venv\Scripts\python.exe -m streamlit run app.py` instead.

## Use

1. Select a chat provider, enter its API key (or Ollama URL), and click **Load LLM models**.
2. Select a chat model. Choose an embedding provider independently. Local Sentence Transformers is the default; select a model directly. For other providers enter a key or URL and click **Load embedding models**.
3. Upload PDF, TXT or HTML documents and click **Process documents**.
4. Ask questions and expand source references. Start a new chat, reopen a saved chat, or download the current conversation as PDF.
5. Changing provider, model, key or documents requires processing again. Reopening a chat restores messages, not its index; select and process the relevant documents before asking further questions.

Ollama must be installed and running with suitable models pulled. Local embeddings download on first use. Cloud model providers receive retrieved passages and conversation context; API embedding providers receive document chunks. Use public documents for demonstrations. Keys are masked in the UI and not written to the chat database. Do not commit keys. Chat history is local, single-user storage, not a secure multi-user system.

## Architecture

Upload → extract → chunk → embed → FAISS index. Question → retrieve → LLM with evidence → cited answer or abstention. SQLite stores chat history; ReportLab exports PDFs.

## Repository

- `app.py`: Streamlit interface
- `src/providers.py`: provider discovery and model creation
- `src/documents.py`: extraction and chunking
- `src/rag.py`: retrieval and answer generation
- `src/storage.py`, `src/pdf_export.py`: history and export
- `eval/`: fictional sample law, 15 questions and OpenAI evaluation script
- `tests/`: basic tests

## Testing

Run `pytest -q`. For the sample evaluation set `OPENAI_API_KEY` in the environment and run `python -m eval.run_eval --model YOUR_MODEL_ID`. Review factual accuracy and citation support manually; the script checks answer/abstention behavior, not legal correctness. The sample law is fictional. Use official legal sources for the final report. Add actual results and screenshots after testing.

## Limitations

Scanned PDFs require OCR before upload. Model discovery does not guarantee access or compatibility. Retrieval and generation can make mistakes. The index must be rebuilt after restarting. Live provider calls and end-to-end execution have not been verified in this environment.

## References

LangChain: https://python.langchain.com/ ; Streamlit: https://docs.streamlit.io/ ; FAISS: https://github.com/facebookresearch/faiss ; Sentence Transformers: https://sbert.net/ .
