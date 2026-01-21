import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from src.rag.pdf_parser import PDFParser
from src.rag.vector_store import VectorStore
from dotenv import load_dotenv

vector_store = VectorStore()
vector_store.load_local("./faiss_storage")
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

os.environ["GOOGLE_API_KEY"]  = os.getenv("GOOGLE_AI_STUDIO_API_KEY")
model = init_chat_model("google_genai:gemini-2.5-flash-lite")

load_dotenv()
@tool
def retrieve_context(query: str) -> str:
    """Retrieve information to help answer a query"""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs


def main():
    # parser = PDFParser(api_key=os.getenv("LLAMA_CLOUD_API_KEY"))
    # print("=" * 60)
    # print("PARSING PDFS AND CREATING VECTOR STORE WITH GEMINI")
    # print("=" * 60)

    #vector_store = parser.parse_and_index_documents("./data/books")
    tools = [retrieve_context]

    prompt = (
        """
        You are an expert in algorithmic trading. Use the following context to answer the question.
            If you don't know the answer, say you don't know. Don't make up information.
        """
    )

    agent = create_agent(model, tools, system_prompt=prompt)
    query = (
        "What is mean reversion"
    )

    for event in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values",
    ):
        event["messages"][-1].pretty_print()
    

       
if __name__ == "__main__":
    main()