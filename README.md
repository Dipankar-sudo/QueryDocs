# QueryDocs – AI-Powered Document Question Answering System using RAG

QueryDocs is a general-purpose document question-answering application. Upload PDF, TXT, or DOCX files on any subject, build a searchable index, and ask questions answered from the uploaded content.

## Features
- Upload 5–10 PDF, TXT, or DOCX files on any subject. At least five files must contain readable text before indexing.
- Extract PDF text page by page; retain source filenames and PDF page numbers in citations.
- Split extracted text into word-based chunks with configurable size and overlap (defaults: 250 words and 40 words).
- Generate normalized embeddings with `sentence-transformers/all-MiniLM-L6-v2` and index them using FAISS `IndexFlatIP`.
- Retrieve the four most relevant chunks by default and show the passages with similarity scores and source labels.
- Generate answers with the Groq API and `openai/gpt-oss-20b` by default. The assistant uses retrieved document text as its primary source, cites retrieved passages, and responds `I don't know based on the uploaded documents.` when the context does not support an answer.
- Reject generated answers with missing or unverified source citations.
- Clear the previous index before a rebuild and when selected uploads change, so a failed rebuild cannot leave an older index active.
- Show actionable errors for missing dependencies, unreadable files, missing API keys, and Groq request failures.

## Project structure
```text
.
├── app.py
├── rag_core.py
├── requirements.txt
├── .env.example
├── README.md
├── RESULTS_NOTE_TEMPLATE.md
├── tests/
│   └── test_rag_core.py
└── data/
    └── Example TXT documents
```

## Requirements
- Python 3.10 or newer. On Windows, 64-bit Python 3.10–3.13 is recommended, subject to FAISS wheel availability.
- An internet connection to download the embedding model and call the Groq API.
- A Groq API key, entered in the sidebar or made available as `GROQ_API_KEY`.

## Setup (Windows PowerShell)
1. Open the project folder in VS Code.
2. Create and activate a virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Install the declared dependencies:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
4. Set `GROQ_API_KEY` in your environment or in a local `.env` file. The default model is `openai/gpt-oss-20b`; `GROQ_MODEL` can override it. Do not overwrite an existing `.env` file, and keep it private.
5. Start the application:
   ```powershell
   streamlit run app.py
   ```

## Setup (macOS / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set `GROQ_API_KEY` in the environment or a local `.env` file, then run:
```bash
streamlit run app.py
```

## Use the application
1. Open the local Streamlit URL (usually `http://localhost:8501`).
2. Upload 5–10 readable PDF, TXT, or DOCX files about any subject.
3. Choose the chunk size and overlap, then build the knowledge base. Empty or unreadable files are reported and are not counted toward the minimum of five successfully indexed documents.
4. Ask a question and inspect the retrieved passages and source citations. PDF citations include a page number; TXT and DOCX citations include the filename and chunk number.
5. Questions not supported by the uploaded documents should receive the exact response `I don't know based on the uploaded documents.`

## Implementation and tests
- `rag_core.py` contains document extraction, chunk validation, FAISS indexing, retrieval, metadata labels, and citation checks.
- `app.py` provides the Streamlit interface and Groq request handling. When retrieval returns no passages, the app returns the required unknown-answer response without calling Groq.
- Generated answers must cite at least one exact label from the retrieved chunks; missing or invented citations are withheld.
- Unit tests use mocked embedding and index objects. They do not call Groq or validate live model behavior.

Run the tests from the project root:
```powershell
python -m unittest discover -s tests -v
```

## Limitations and security
- The index is held in Streamlit session state and is rebuilt after the session ends.
- Scanned or image-only PDFs need OCR, which is not included.
- Similarity ranking does not guarantee relevance. Verify important answers against the cited passages.
- Groq model availability and API quotas depend on the supplied key and account. Automated tests do not make a live API request.
- Never commit API keys, `.env`, private documents, or personal information.
