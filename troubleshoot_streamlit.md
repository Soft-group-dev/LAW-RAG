# Troubleshooting Streamlit Launch

You tried to run:
```powershell
streamlit run yourscript.py
```
but the file *yourscript.py* does not exist in the project directory, which caused the error.

## Correct command
The Streamlit UI for this RAG demo lives in **src/app.py**. Run it from the project root:
```powershell
# Activate the virtual environment (if not already active)
.venv\Scripts\Activate.ps1

# Launch the UI
streamlit run src/app.py
```

## Common pitfalls
| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `File does not exist: yourscript.py` | Wrong script name/path | Use `src/app.py` as shown above |
| `ImportError: No module named 'faiss'` | Dependencies not installed | `pip install -r requirements.txt` (FAISS version updated to ≥1.12.0) |
| `ModuleNotFoundError: No module named 'dotenv'` | `.env` not loaded | Install `python-dotenv` (already in requirements) and ensure the file is named `.env` (not `.env.sample`). |
| UI shows “FAISS index not found” | Index not built | Run `python build_index.py` after adding documents. |

## Step‑by‑step full workflow
1. **Create/activate virtual env**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. **Install packages**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Prepare environment variables**
   ```powershell
   copy .env.sample .env
   # edit .env – set LLM_PROVIDER and any API keys you need
   ```
4. **Build the FAISS index** (run whenever you add or change source files)
   ```powershell
   python build_index.py
   ```
5. **Start the UI**
   ```powershell
   streamlit run src/app.py
   ```
6. Open the shown URL (usually http://localhost:8501) in a browser, type a question and press **Javob olish**.

---
If you encounter any other error messages, paste the exact output here and I’ll help you fix it.

