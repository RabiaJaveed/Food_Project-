# Pakistan Food Composition AI Assistant

A chat app that answers nutrition questions from the Pakistan Food Composition Table PDF, with page references.

## Features
Food lookups, comparisons, rankings, multi-nutrient filters, category averages, follow-up questions, a parsed-row checker and index caching.

## Technology and architecture
Streamlit, Groq (`openai/gpt-oss-120b`), FAISS, FastEmbed (`BAAI/bge-small-en-v1.5`, a free Hugging Face model, lighter than Sentence Transformers), LangChain text splitter, PyPDF.

PDF → text in layout mode → rows and chunks → embeddings → FAISS → retrieval → Python calculations → Groq answer.

## Project structure
`app.py`, `requirements.txt`, `README.md`. The PDF is data: name it `food_table.pdf` and place it beside `app.py`.

## Prerequisites
Python 3.11, a free Groq API key from console.groq.com, and the PDF (text-based, not scanned).

## API key and settings
| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | required | none |
| `GROQ_MODEL` | Groq model | `openai/gpt-oss-120b` |
| `PDF_PATH` | PDF location | `food_table.pdf` |
| `MIN_SCORE` | retrieval threshold, 0 to 1 | `0.55` |

## Google Colab
1. Upload `app.py`, `requirements.txt` and `food_table.pdf` in the Files panel.
2. Add `GROQ_API_KEY` under Secrets (key icon) and enable notebook access.
3. Run:
```python
!pip install -q -r requirements.txt
import os
from google.colab import userdata
os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
get_ipython().system_raw("streamlit run app.py --server.port 8501 > app.log 2>&1 &")
!./cloudflared tunnel --url http://localhost:8501
```
4. Open the `trycloudflare.com` link. Anyone with the link can use your app and your Groq quota.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GROQ_API_KEY="your-key" # PowerShell: $env:GROQ_API_KEY="your-key"
streamlit run app.py
```

## Upload to GitHub (web)
1. Create a repository.
2. Choose **Add file → Upload files**, add the three files and `food_table.pdf` (25 MB limit for web uploads), then commit.
3. Never upload an API key. Use a private repository if you may not redistribute the PDF.

## Deploy on Render
1. **New → Web Service**, connect the repository.
2. Runtime: Python 3.
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. Environment: `GROQ_API_KEY`, and `PYTHON_VERSION` = `3.11.9`.
6. Deploy.

Render's filesystem is temporary, so `.index/` is rebuilt from the PDF after a restart or redeploy. A PDF uploaded in the sidebar is not saved; commit it for permanent use. Free instances have limited memory and sleep when idle.

## Usage examples
- How much calcium is in milk?
- Compare wheat and rice.
- Which foods are rich in iron?
- Find foods with high protein and low fat.

## Troubleshooting
| Problem | Fix |
|---|---|
| Key rejected or missing | Check `GROQ_API_KEY`, then restart. |
| Model error | Set `GROQ_MODEL` to a current model from Groq's model page. |
| No text extracted | The PDF is scanned. Run OCR first. |
| 0 food rows parsed | The table layout does not match the parser (see below). |
| Out of memory on Render | Use a larger instance. |
| First start is slow | The embedding model downloads and the index is built. |

## Accuracy limitations and source
- Source: the Pakistan Food Composition Table PDF you supply. Cite its publisher and year.
- A row is mapped to columns only if its value count equals the header's column count. Rows with blank cells, split headers or wrapped names are left as searchable text and are **excluded from rankings**, so a "highest" result may not cover the whole table.
- A matching count does not prove the column order or units are right. Before relying on results, compare several pages with **Check parsed rows against the PDF**.
- Units and the per-100 g basis are shown as not detected when the page does not make them clear.
- For education only; not medical or dietary advice.
