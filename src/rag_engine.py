import sys
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass
import os
import base64
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_community.document_loaders import (
    PyPDFLoader,
    CSVLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv()

CHROMA_DIR = "data/chroma_db"

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vision_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)


def get_vectorstore() -> Chroma:
    """Connects to (or creates) the persistent local ChromaDB vector store."""
    return Chroma(
        collection_name="scanned_documents",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def _scan_image_with_gemini(file_path: str) -> list[Document]:
    """Uses Gemini Vision to extract text and tables from scanned images (.png, .jpg)."""
    with open(file_path, "rb") as img_file:
        img_b64 = base64.b64encode(img_file.read()).decode("utf-8")

    ext = os.path.splitext(file_path)[1].lower().lstrip(".")
    mime_type = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": "Extract all text, numbers, and tables from this document image accurately. Preserve structure where possible.",
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{img_b64}"},
            },
        ]
    )
    response = vision_llm.invoke([message])
    return [Document(page_content=response.content, metadata={"page": 0})]

def load_any_document(file_path: str) -> list[Document]:
    """Routes the file to the appropriate loader based on its extension."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext == ".csv":
        return CSVLoader(file_path, encoding="utf-8").load()
    elif ext in (".txt", ".md"):
        return TextLoader(file_path, encoding="utf-8").load()
    elif ext == ".docx":
        return Docx2txtLoader(file_path).load()
    elif ext in (".png", ".jpg", ".jpeg", ".webp"):
        return _scan_image_with_gemini(file_path)
    else:
        raise ValueError(f"Unsupported file type: '{ext}'. Supported: .pdf, .csv, .txt, .md, .docx, .png, .jpg")


def scan_and_index_document(file_path: str) -> str:
    """Loads any supported document, chunks it, and indexes it into ChromaDB."""
    if not os.path.exists(file_path):
        return f"Error: File not found at {file_path}"

    try:
        raw_docs = load_any_document(file_path)
    except ValueError as e:
        return str(e)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(raw_docs)
    filename = os.path.basename(file_path)
    for chunk in chunks:
        chunk.metadata["source_file"] = filename

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)

    return f"Successfully scanned '{filename}' ({len(raw_docs)} sections/rows, {len(chunks)} chunks indexed)."


def search_documents(query: str, k: int = 4) -> str:
    """Runs semantic search over all indexed documents and returns formatted results."""
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search(query, k=k)

    if not results:
        return "No relevant information found in the indexed documents."

    formatted = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source_file", "Unknown")
        page = doc.metadata.get("page", doc.metadata.get("row", 0))
        formatted.append(f"[{i}] Source: {source} (Section/Row {page})\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted)


if __name__ == "__main__":
    print(scan_and_index_document("data/uploads/sample.pdf"))
    print("\n--- SEARCH TEST ---\n")
    print(search_documents("Which invoice is overdue and how much is it?"))