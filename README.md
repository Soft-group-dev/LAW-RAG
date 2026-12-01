# Retrieval‑Augmented Generation (RAG) Demo

## Overview
This lightweight project demonstrates a **RAG** pipeline that:
1. Loads plain‑text, markdown and PDF documents from the `data/` folder.
2. Embeds them with **Sentence‑Transformer** (`all‑mpnet‑base‑v2`).
3. Stores the vectors in a **FAISS** index.
4. Retrieves the most relevant chunks for a user query.
5. Generates a response using the configured LLM (OpenAI, Gemini or a local Llama‑2 model).
6. Presents a simple **Streamlit** web UI.

## Directory layout
```
RAG/
├─ data/                # Your source documents (PDF/TXT/MD)
│   ├─ intro.txt
│   ├─ sample1.txt
│   ├─ history_uz.md
│   └─ culture_uz.txt
├─ src/                # Core Python modules
│   ├─ loaders.py
│   ├─ embed.py
│   ├─ retrieve.py
│   ├─ llm.py
│   └─ app.py
├─ build_index.py      # One‑time script to create/update the FAISS index
├─ .env.sample         # Environment variables template
├─ requirements.txt
└─ README.md            # (this file)
```

## Quick start (local)
```powershell
# 1️⃣ Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2️⃣ Install dependencies
pip install -r requirements.txt

# 3️⃣ Prepare the .env file
copy .env.sample .env
#   Edit .env and set your LLM provider + API keys (if needed)

# 4️⃣ Build the FAISS index (run after you add/modify documents)
python build_index.py

# 5️⃣ Launch the UI
streamlit run src/app.py
```
Open `http://localhost:8501` in a browser, type a question (e.g. `O'zbekiston tarixida qaysi yilda mustaqillik e'lon qilingan?`) and press **Javob olish**.

## Using Docker (optional)
A Dockerfile is provided for a reproducible container.
```powershell
# Build the image
docker build -t rag-demo .

# Run the container (expose Streamlit port 8501)
#   Mount a local `data/` directory if you want to add your own files.

docker run -p 8501:8501 \
    -v ${PWD}\data:/app/data \
    -e LLM_PROVIDER=openai \
    -e OPENAI_API_KEY=YOUR_KEY \
    rag-demo
```
Then visit `http://localhost:8501` as above.

## Adding new documents
1. Place any `.pdf`, `.txt` or `.md` file inside `data/`.
2. Re‑run `python build_index.py` to update the FAISS index.
3. Restart the UI if it’s already running.

## Testing the pipeline without the UI
You can quickly verify that retrieval works with a small script:
```python
# test_query.py
from retrieve import get_relevant_documents
from llm import generate_answer

query = "O'zbekiston madaniyatida qaysi an'anaviy raqs mashhur?"
docs = get_relevant_documents(query, top_k=3)
print("Top documents:")
for i, d in enumerate(docs, 1):
    print(f"{i}. {d.metadata.get('source','')}: {d.page_content[:120]}…")

answer = generate_answer(query, docs)
print("\nGenerated answer:\n", answer)
```
Run it with `python test_query.py` – it will print the retrieved snippets and the LLM’s answer.

## Environment variables (`.env`)
| Variable | Description |
|----------|-------------|
| `LLM_PROVIDER` | `openai`, `gemini` or `local` |
| `OPENAI_API_KEY` | Your OpenAI key (if using OpenAI) |
| `GEMINI_API_KEY` | Your Gemini key (if using Gemini) |
| `LOCAL_MODEL_PATH` | Path to a HuggingFace checkpoint for a local LLM |

## Troubleshooting
- **FAISS index not found** – run `python build_index.py` first.
- **API key errors** – double‑check the variable names in `.env` and that the file is loaded (Streamlit automatically loads it via `python‑dotenv`).
- **Out‑of‑memory on local LLM** – use a smaller checkpoint or switch to an API‑based provider.

---
Feel free to extend the UI, add more document types, or plug in a different vector store (e.g., Chroma or Pinecone). Happy hacking! 🚀

