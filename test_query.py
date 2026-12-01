import sys, os
# Add the src directory to the import path
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(src_path)

from retrieve import get_relevant_documents

query = "O'zbekiston mustaqillik yili"
docs = get_relevant_documents(query, top_k=3)
print(f"Query: {query}\n")
for i, d in enumerate(docs, 1):
    print(f"--- Document {i} ---")
    snippet = d.page_content.strip().replace('\n', ' ')[:300]
    print(snippet + ('...' if len(d.page_content) > 300 else ''))

