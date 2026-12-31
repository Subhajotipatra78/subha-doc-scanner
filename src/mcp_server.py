import os
from mcp.server.fastmcp import FastMCP
from rag_engine import scan_and_index_document, search_documents, get_vectorstore

mcp = FastMCP("DocumentScannerMCP")

@mcp.tool()
def scan_document(file_path: str) -> str:
    """
    Scans and indexes a document (.pdf, .csv, .txt, .docx, or image) into the vector database.
    Use this tool whenever the user provides a new file path to read or analyze.
    """
    return scan_and_index_document(file_path)


@mcp.tool()
def query_documents(query: str, num_results: int = 4) -> str:
    """
    Searches the indexed documents for relevant information using semantic search.
    Use this tool to answer questions, find specific facts, or check policies in scanned files.
    """
    return search_documents(query, k=num_results)


@mcp.tool()
def list_indexed_files() -> str:
    """
    Lists all unique document filenames currently stored in the vector database.
    Use this tool to check which files have already been scanned before searching.
    """
    vectorstore = get_vectorstore()
    data = vectorstore.get(include=["metadatas"])
    metadatas = data.get("metadatas", [])

    if not metadatas:
        return "No documents have been scanned yet."

    files = sorted({m.get("source_file", "Unknown") for m in metadatas if m})
    return "Indexed documents:\n- " + "\n- ".join(files)


if __name__ == "__main__":
    mcp.run(transport="stdio")