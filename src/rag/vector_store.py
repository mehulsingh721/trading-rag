import os
from pathlib import Path
from time import sleep
from typing import List, Optional
from langchain_core.documents import Document as LangChainDocument
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

class VectorStore:
    def __init__(
        self, 
        embedding_model: str = "gemini-embedding-001",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        batch_size: int = 50,
        batch_delay: float = 40.0,
        use_paid_tier: bool = False
    ):
        """
        Initialize FAISS vector store with Gemini embeddings
        
        Args:
            embedding_model: Gemini embedding model to use
                - models/embedding-001: 768 dimensions, optimized for retrieval
                - models/text-embedding-004: Latest model
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            batch_size: Number of chunks to embed per batch (default: 50)
            batch_delay: Seconds to wait between batches (default: 40.0)
                         Gemini free tier: 100 requests/min
                         batch_size=50, delay=40s keeps under limit
            use_paid_tier: If True, uses settings optimized for paid tier (1000 req/min)
                          Overrides batch_size and batch_delay
        """

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=os.getenv("GOOGLE_AI_STUDIO_API_KEY")
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        # Auto-configure for paid tier
        if use_paid_tier:
            self.batch_size = 1000  # Large batch
            self.batch_delay = 1.0   # Minimal delay
            print("🚀 Using paid tier settings: batch_size=1000, delay=1.0s")
        else:
            self.batch_size = batch_size
            self.batch_delay = batch_delay
            print(f"📊 Using free tier settings: batch_size={batch_size}, delay={batch_delay}s")
        
        self.vectorstore = None

    def create_and_store_embeddings(
        self,
        documents: List[LangChainDocument],
        index_name: str = "faiss_index"
    ):
        """
        Chunk documents, create embeddings in BATCHES with rate limit handling

        Args:
            documents: List of LangChain documents
            index_name: Name for the FAISS index
        """
        print(f"\n📄 Processing {len(documents)} documents...")

        # Step 1: Split documents into chunks
        print("✂️  Splitting documents into chunks...")
        texts = self.text_splitter.split_documents(documents)
        print(f"✓ Created {len(texts)} chunks")

        # Step 2: Create embeddings in BATCHES to avoid rate limits
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        print(f"\n🔄 Creating embeddings in {total_batches} batches (batch size: {self.batch_size})...")
        
        # Process first batch to initialize FAISS
        first_batch = texts[:self.batch_size]
        print(f"\n[Batch 1/{total_batches}] Processing {len(first_batch)} chunks...")
        
        try:
            self.vectorstore = FAISS.from_documents(
                documents=first_batch,
                embedding=self.embeddings,
            )
            print(f"✓ Batch 1 complete. Vectors: {self.vectorstore.index.ntotal}")
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                print(f"⚠️  Rate limit hit! Waiting 60s before retry...")
                sleep(60)
                self.vectorstore = FAISS.from_documents(
                    documents=first_batch,
                    embedding=self.embeddings,
                )
                print(f"✓ Batch 1 complete (after retry)")
            else:
                raise
        
        # Process remaining batches
        remaining_texts = texts[self.batch_size:]
        num_batches = (len(remaining_texts) + self.batch_size - 1) // self.batch_size
        
        for i in range(num_batches):
            batch_num = i + 2  # Start from 2 since we did batch 1
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, len(remaining_texts))
            batch = remaining_texts[start_idx:end_idx]
            
            # Wait before processing next batch
            print(f"\n⏳ Waiting {self.batch_delay}s before next batch...")
            sleep(self.batch_delay)
            
            print(f"[Batch {batch_num}/{total_batches}] Processing {len(batch)} chunks...")
            
            try:
                self.vectorstore.add_documents(batch)
                print(f"✓ Batch {batch_num} complete. Total vectors: {self.vectorstore.index.ntotal}")
                
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    print(f"⚠️  Rate limit hit! Waiting 60s before retry...")
                    sleep(60)
                    try:
                        self.vectorstore.add_documents(batch)
                        print(f"✓ Batch {batch_num} complete (after retry)")
                    except Exception as retry_error:
                        print(f"❌ Batch {batch_num} failed after retry: {retry_error}")
                        raise
                else:
                    print(f"❌ Error in batch {batch_num}: {e}")
                    raise
        
        print(f"\n{'='*60}")
        print(f"All embeddings created successfully!")
        print(f"   Total vectors: {self.vectorstore.index.ntotal}")
        print('='*60)
        
        return self.vectorstore

    def save_local(self, folder_path: str = "./faiss_storage"):
        """
        Save FAISS index to disk
        
        Args:
            folder_path: Directory to save the FAISS index
        """
        if not self.vectorstore:
            raise ValueError("No vectorstore to save. Create one first.")
        
        print(f"Saving FAISS index to {folder_path}...")
        Path(folder_path).mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(folder_path)
        print("✅ Index saved successfully!")

    def load_local(self, folder_path: str = "./faiss_storage"):
        """
        Load FAISS index from disk
        
        Args:
            folder_path: Directory where FAISS index is stored
        """

        print(f"Loading FAISS index from {folder_path}...")
        self.vectorstore = FAISS.load_local(
            folder_path,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"FAISS index loaded successfully!")
        return self.vectorstore

    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[dict] = None
    ):
        """
        Search for similar documents
        
        Args:
            query: The query string
            k: Number of documents to return
            filter: Optional metadata filter
        """

        if not self.vectorstore:
            raise ValueError("Vectorstore not loaded. Create or load one first.")
        
        print(f"\n Searching for: '{query}'")
        results = self.vectorstore.similarity_search(
            query,
            k=k,
            filter=filter
        )
        return results
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        filter: Optional[dict] = None
    ):
        """
        Search for similar documents with relevance scores
        
        Args:
            query: The query string
            k: Number of documents to return
            filter: Optional metadata filter
            
        Returns:
            List of (Document, score) tuples
        """
        if not self.vectorstore:
            raise ValueError("Vectorstore not loaded. Create or load one first.")
        
        print(f"\nSearching for: '{query}'")
        results = self.vectorstore.similarity_search_with_score(
            query,
            k=k,
            filter=filter
        )
        return results

    def as_retriever(self, search_kwargs: Optional[dict] = None):
        """
        Get a retriever interface for RAG chains
        
        Args:
            search_kwargs: Optional search parameters (e.g., {'k': 5})
        """
        if not self.vectorstore:
            raise ValueError("Vectorstore not loaded.")
        
        if search_kwargs is None:
            search_kwargs = {"k": 5}
        
        return self.vectorstore.as_retriever(
            search_kwargs=search_kwargs
        )
    
    def add_documents(self, documents: List[LangChainDocument]):
        """
        Add more documents to existing vectorstore WITH BATCHING
        
        Args:
            documents: Additional documents to add
        """
        if not self.vectorstore:
            raise ValueError("Vectorstore not loaded. Create or load one first.")
        
        print(f"\nAdding {len(documents)} new documents...")
        
        # Split documents
        texts = self.text_splitter.split_documents(documents)
        print(f"Created {len(texts)} new chunks")
        
        # Add in batches to avoid rate limits
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        print(f"Processing {total_batches} batches...")
        
        for i in range(total_batches):
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, len(texts))
            batch = texts[start_idx:end_idx]
            
            batch_num = i + 1
            print(f"\n[Batch {batch_num}/{total_batches}] Adding {len(batch)} chunks...")
            
            try:
                # Wait before all batches except first
                if i > 0:
                    print(f"   ⏳ Waiting {self.batch_delay}s...")
                    sleep(self.batch_delay)
                
                self.vectorstore.add_documents(batch)
                print(f"Batch {batch_num} added. Total: {self.vectorstore.index.ntotal} vectors")
                
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    print(f"️Rate limit hit! Waiting 60s before retry...")
                    sleep(60)
                    try:
                        self.vectorstore.add_documents(batch)
                        print(f"Batch {batch_num} added (after retry)")
                    except Exception as retry_error:
                        print(f"Batch {batch_num} failed: {retry_error}")
                        raise
                else:
                    print(f"Error in batch {batch_num}: {e}")
                    raise
        
        print(f"\nAll chunks added! Total vectors: {self.vectorstore.index.ntotal}")