import os
from pprint import pprint
from pathlib import Path
from time import sleep
from typing import Optional, Dict, List
from dotenv import load_dotenv
from llama_parse import LlamaParse
from llama_index.core.schema import Document as LlamaDocument
from langchain_core.documents import Document as LangChainDocument
from .vector_store import VectorStore

load_dotenv()

llama_cloud_api = os.getenv("LLAMA_CLOUD_API_KEY")

pprint(llama_cloud_api)

class PDFParser:
    def __init__(self, api_key: Optional[str] = None):
        self.parser = LlamaParse(
            api_key=api_key,
            result_type="markdown",
            verbose=True,
            language="en",
            num_workers=4
        )
    
    def parse_single_pdf(
        self,
        pdf_path: str,
        metadata: Optional[Dict] = None
    ) -> List[LlamaDocument]:
        """
        Parse a single PDF file using LlamaParse

        Args:
            pdf_path: Path to PDF file
            metadata: Optional metadata to attach
        """
        file_name = Path(pdf_path).name
        print(f"Parsing {file_name} with LlamaParse...")

        extra_info = {
            "file_name": file_name,
            "file_path": str(pdf_path)
        }

        if metadata:
            extra_info.update(metadata)
        
        with open(pdf_path, "rb") as f:
            documents = self.parser.load_data(f, extra_info=extra_info)

        return documents;
    
    def parse_directory(self, directory_path: str, metadata: Optional[Dict] = None) -> List[LlamaDocument]:
        """
        Parse all PDFs in a directory
        
        Args:
            directory_path: Path to directory containing PDFs
            metadata: Optional metadata to attach to all documents
            
        Returns:
            List of LlamaIndex documents from all PDFs
        """

        directory = Path(directory_path)
        pdf_files = list(directory.glob("*.pdf"))

        if not pdf_files:
            print("No PDF files found in directory")
            return []
        
        print(f"\nFound {len(pdf_files)} PDF(s) in {directory.name}")

        all_documents = []

        for file in pdf_files:
            try:
                file_metadata = metadata.copy() if metadata else {}
                file_metadata["source_file"] = file.name
                docs = self.parse_single_pdf(str(file), file_metadata)
                all_documents.extend(docs)
            except Exception as e:
                print(f"Error parsing {file.name}: {e}")
        return all_documents
    
    def save_markdown_output(self, documents: List[LlamaDocument], output_path: str = "../../parsed_output"):
        """
            Save parsed markdown to files for inspection
            Args:
                documents: List of parsed documents
                output_path: Directory to save markdown files
        """

        output_dir = Path(output_path)
        output_dir.mkdir(exist_ok=True)

        print(f"\nSaving markdown outputs to {output_path}...")

        for i, doc in enumerate(documents):
            source_file = doc.metadata.get("file_name", f"document_{i}")
            print(f"Source file without stem {Path(source_file)}")
            output_file = output_dir / f"{Path(source_file).stem}_{i}.md"

            with open(output_file, "w", encoding="utf-8") as f:
                f.write(f"# {source_file}\n\n")
                f.write(f"**Metadata:** {doc.metadata}")
                f.write("---\n\n")
                f.write(doc.text)
                
            print(f"Saved: {output_file.name}")

        print(f"Saved: {len(documents)} markdown files")

    def parse_and_index_documents(self, base_path: str = "../data/books"):
        """Complete pipeline: Parse PDFs -> Convert -> Chunk -> Embed -> Store"""
        
        # Step 1: Parse all PDFs with LlamaParse
        llama_documents = self.parse_directory(base_path)
        pprint(llama_documents)
        if not llama_documents:
            print("No documents parsed")
            return None
        
        # Step 2: Save markdown for inspection
        # self.save_markdown_output(llama_documents, "./parsed_output")

        # Step 3: Convert to LangChain format
        langchain_documents = self.convert_to_langchain(llama_documents)
        
        # Step 4: Chunk and embed with rate limit handling
        vector_store = VectorStore(
            embedding_model="gemini-embedding-001",
            chunk_size=1000,
            chunk_overlap=200,
            use_paid_tier=True  # Set to True when you upgrade to paid tier
            # When use_paid_tier=True, batching is minimal (1000 chunks, 1s delay)
            # Or manually set: batch_size=50, batch_delay=40.0 for free tier
        )

        # Create embeddings (batching happens automatically inside)
        vector_store.create_and_store_embeddings(langchain_documents)
        
        # Save to disk
        vector_store.save_local("./faiss_storage")
        
        return vector_store
    
    def convert_to_langchain(self, llama_documents: List[LlamaDocument]):
        """
        Convert LlamaIndex documents to LangChain documents
        
        Args:
            llama_documents: List of LlamaIndex documents
            
        Returns:
            List of LangChain documents
        """
        print(f"\nConverting {len(llama_documents)} LlamaIndex documents to LangChain format...")

        langchain_docs = []

        for doc in llama_documents:
            langchain_doc = LangChainDocument(
                page_content=doc.text,
                metadata=doc.metadata
            )
            langchain_docs.append(langchain_doc)
        
        print(f"Converted {len(langchain_docs)} documents")
        return langchain_docs
