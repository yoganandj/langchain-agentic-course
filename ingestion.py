import os

from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore




load_dotenv()  # Load environment variables from .env file



if __name__ == "__main__":
    # Example usage of the ingestion module
    loader = UnstructuredLoader("/home/yoga/courses/langchain-agentic-course/mediumblog1.txt", chunking_strategy="basic", max_characters=10000000)
    documents = loader.load()
    
    print("splitting documents....")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print(f"Number of chunks: {len(texts)} created")
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    print("ingesting...")
    vectorstore = PineconeVectorStore.from_documents(
        texts,
        embeddings,
        index_name=os.environ.get("INDEX_NAME")
    )
    print("finished ingesting...")
    