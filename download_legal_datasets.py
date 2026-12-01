"""download_legal_datasets.py

Downloads:
1. `sukhrobnurali/uzbek-legal-corpus-v1` (articles, documents, parallel_uz_ru parquet files)
2. `Alii2004/lexuz-legislation` (Lex.uz legislation parquet files)
into `data/` and inspects their schemas with DuckDB.
"""

from pathlib import Path
from huggingface_hub import snapshot_download
import duckdb

DATA_DIR = Path(__file__).resolve().parent / "data"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/2] Downloading `sukhrobnurali/uzbek-legal-corpus-v1`...")
    dir1 = DATA_DIR / "uzbek-legal-corpus-v1"
    snapshot_download(
        repo_id="sukhrobnurali/uzbek-legal-corpus-v1",
        repo_type="dataset",
        local_dir=str(dir1),
    )

    print("[2/2] Downloading `Alii2004/lexuz-legislation`...")
    dir2 = DATA_DIR / "lexuz-legislation"
    # Download representative legislation shards (train-00000 to train-00015 + README) for fast & complete indexing, or all shards
    snapshot_download(
        repo_id="Alii2004/lexuz-legislation",
        repo_type="dataset",
        local_dir=str(dir2),
        allow_patterns=[
            "README.md",
            "data/train-0000*.parquet",
            "data/train-0001*.parquet",
        ],
    )

    con = duckdb.connect()
    print("\n=== Schema of sukhrobnurali/uzbek-legal-corpus-v1 (articles) ===")
    p_art = str(dir1 / "articles" / "train-00000-of-00001.parquet").replace("\\", "/")
    print(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p_art}')").fetchall())
    print("Row count:", con.execute(f"SELECT count(*) FROM read_parquet('{p_art}')").fetchone()[0])
    print("Sample row:", con.execute(f"SELECT * FROM read_parquet('{p_art}') LIMIT 1").fetchall())

    print("\n=== Schema of sukhrobnurali/uzbek-legal-corpus-v1 (documents) ===")
    p_doc = str(dir1 / "documents" / "train-00000-of-00001.parquet").replace("\\", "/")
    print(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p_doc}')").fetchall())
    print("Row count:", con.execute(f"SELECT count(*) FROM read_parquet('{p_doc}')").fetchone()[0])

    print("\n=== Schema of Alii2004/lexuz-legislation ===")
    p_lex = str(dir2 / "data" / "train-00000.parquet").replace("\\", "/")
    print(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p_lex}')").fetchall())
    p_lex_all = str(dir2 / "data" / "*.parquet").replace("\\", "/")
    print("Row count (downloaded shards):", con.execute(f"SELECT count(*) FROM read_parquet('{p_lex_all}')").fetchone()[0])
    print("Sample row:", con.execute(f"SELECT * FROM read_parquet('{p_lex}') LIMIT 1").fetchall())


if __name__ == "__main__":
    main()

