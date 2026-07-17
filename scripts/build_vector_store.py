import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_config
from app.rag.rag_pipeline import RAGPipeline

def main():
    config = get_config()
    pipeline = RAGPipeline(config)
    pipeline.rebuild()
    print(f"Vector store rebuilt with {len(pipeline.store.chunks)} chunks "
          f"at {pipeline.vector_store_path}")

if __name__ == "__main__":
    main()
