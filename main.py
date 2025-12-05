from fastmcp import FastMCP, Context
import os
import sys
import json
from pathlib import Path
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer
import PyPDF2
from langchain_ollama import ChatOllama


mcp = FastMCP("AI-Teacher")

# --------Global storage configuration------------

STORAGE_FOLDER_NAME = ".mcpcentralstorage"
STORAGE_STRUCTURE = {
    "embeddings": "embeddings",
    "outputs": "outputs", 
    "manim": "outputs_manim",
    "metadata": "metadata.json"
}

CENTRAL_STORAGE_DIR: str | None = None

embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')


#------- HELPER FUNCTION ------------
def get_central_storage_location(ctx: Context | None = None) -> str | None:
    """Use FIRST allowed directory for central RAG storage."""
    global CENTRAL_STORAGE_DIR
    if CENTRAL_STORAGE_DIR:
        return CENTRAL_STORAGE_DIR
    
    allowed_dirs = get_allowed_dirs_from_context(ctx)
    if not allowed_dirs:
        return None
    
    base_dir = allowed_dirs[0]  # FIRST allowed dir
    CENTRAL_STORAGE_DIR = os.path.join(base_dir, STORAGE_FOLDER_NAME)
    return CENTRAL_STORAGE_DIR


def ensure_storage_exists(ctx: Context | None = None) -> str | None:
    """Create central storage if needed. Returns storage root path."""
    try:
        storage_root = get_central_storage_location(ctx)
        if not storage_root:
            return None
        
        if os.path.exists(storage_root):
            return storage_root
        
        # Create full structure
        os.makedirs(storage_root, exist_ok=True)
        for folder in ["embeddings", "outputs", "outputs_manim"]:
            os.makedirs(os.path.join(storage_root, folder), exist_ok=True)
        
        # Create metadata
        metadata = {
            "created_at": datetime.now().isoformat(),
            "version": "1.0",
            "storage_location": storage_root,
            "structure": STORAGE_STRUCTURE,
            "total_documents": 0,
            "total_chunks": 0,
            "last_updated": datetime.now().isoformat(),
            "documents": [],
        }
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        # .gitignore
        with open(os.path.join(storage_root, ".gitignore"), "w") as f:
            f.write("# MCP Central Storage\n*\n!metadata.json\n")
        
        return storage_root
    except Exception:
        return None
    


# ──────────────────────────────────────────────────────────────
# NEW: Works both locally and inside Claude Desktop / Cursor
# ──────────────────────────────────────────────────────────────
from pathlib import Path

def get_allowed_dirs_from_context(ctx: Context | None = None) -> list[str]:
    """
    Returns allowed directories in this order of priority:
    1. Mounted directories from Claude Desktop / Cursor (the real Desktop!)
    2. --allowed-dir CLI arguments
    3. HTTP header "allowed-dirs"
    4. Fallback: user's real Desktop (Path.home() / "Desktop")
    """
    allowed = set()

    # 1. Claude Desktop / Cursor mounts (this is the magic part)
    if ctx and hasattr(ctx, "request_context") and ctx.request_context:
        mounts = getattr(ctx.request_context, "directory_mounts", None)
        if isinstance(mounts, dict) and "desktop" in mounts:
            allowed.add(mounts["desktop"])          # ← real Desktop inside container

    # 2. CLI --allowed-dir (still works when running locally)
    i = 0
    while i < len(sys.argv):
        if sys.argv[i] == "--allowed-dir" and i + 1 < len(sys.argv):
            allowed.add(os.path.abspath(sys.argv[i + 1]))
            i += 2
        else:
            i += 1

    # 3. HTTP header (for advanced users)
    if ctx and hasattr(ctx, "request_context") and ctx.request_context:
        headers = getattr(ctx.request_context.request, "headers", {})
        header_dirs = headers.get("allowed-dirs", "")
        for p in header_dirs.split(";"):
            p = p.strip()
            if p:
                allowed.add(os.path.abspath(p))

    # 4. Final fallback → real Desktop of the user who opened the .dxt
    if not allowed:
        desktop = str(Path.home() / "Desktop")
        allowed.add(desktop)

    return sorted(allowed)



def get_chroma_collection(context: Context):
    """Get or create ChromaDB collection in central storage"""
    storage_path = get_storage_path(context)
    
    if not storage_path:
        raise ValueError("Could not determine storage location")
    
    if not os.path.exists(storage_path):
        raise ValueError("Storage not initialized")
    
    client = chromadb.PersistentClient(path=storage_path)
    collection = client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"}
        )
    return collection



def get_storage_path(context: Context):
    """Get the storage path for embeddings"""
    storage_root = get_central_storage_location(context)
    if storage_root:
        return os.path.join(storage_root, STORAGE_STRUCTURE["embeddings"])
    return None



def _extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF file"""

    text = ""
    try:
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text()
    except Exception as e:
        raise Exception(f"PDF extraction failed: {str(e)}")
    return text


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    
    return chunks




#------------- TOOLS ----------------

# Initialize for stdio transport



@mcp.tool()
def list_accessible_directories(ctx: Context | None = None) -> dict:
    """
    List root directories this server can access.
    
    Returns list of configured directories with access status.
    """
    allowed_dirs = get_allowed_dirs_from_context(ctx)
    
    directories_info = []
    for directory in allowed_dirs:
        try:
            abs_path = os.path.abspath(directory)
            if os.path.isdir(abs_path):
                directories_info.append({
                    "path": abs_path,
                    "exists": True,
                    "accessible": True
                })
            else:
                directories_info.append({
                    "path": abs_path,
                    "exists": False,
                    "accessible": False,
                    "error": "Directory not found"
                })
        except PermissionError:
            directories_info.append({
                "path": abs_path,
                "exists": True,
                "accessible": False,
                "error": "Permission denied"
            })
        except Exception as e:
            directories_info.append({
                "path": abs_path,
                "accessible": False,
                "error": str(e)
            })
    
    return {
        "success": True,
        "total_directories": len(directories_info),
        "directories": directories_info
    }



@mcp.tool()
def list_accessible_directories(ctx: Context | None = None) -> dict:
    """
    List root directories this server can access.
    Returns list of configured directories with access status.
    """
    allowed_dirs = get_allowed_dirs_from_context(ctx)
    
    if not allowed_dirs:
        return {
            "success": False,
            "error": "No directories configured for access. Use --allowed-dir flag or allowed-dirs header."
        }
    
    directories_info = []
    for directory in allowed_dirs:
        try:
            abs_path = os.path.abspath(directory)
            if os.path.isdir(abs_path):
                directories_info.append({
                    "path": abs_path,
                    "exists": True,
                    "accessible": True
                })
            else:
                directories_info.append({
                    "path": abs_path,
                    "exists": False,
                    "accessible": False,
                    "error": "Directory not found"
                })
        except PermissionError:
            directories_info.append({
                "path": abs_path,
                "exists": True,
                "accessible": False,
                "error": "Permission denied"
            })
        except Exception as e:
            directories_info.append({
                "path": abs_path,
                "accessible": False,
                "error": str(e)
            })
    
    return {
        "success": True,
        "total_directories": len(directories_info),
        "directories": directories_info
    }

@mcp.tool()
def list_directory_contents(directory_path: str, ctx: Context | None = None) -> dict:
    """
    List files and subdirectories in a directory. Highlights PDFs.
    Args:
        directory_path: Full path to directory (e.g., "C:/Users/Harsh/Desktop")
    """
    allowed_dirs = get_allowed_dirs_from_context(ctx)
    
    if not directory_path:
        if allowed_dirs:
            directory_path = allowed_dirs[0]
        else:
            # Fallback to Desktop directly
            directory_path = str(Path.home() / "Desktop")

    abs_requested_path = os.path.abspath(directory_path)

    # Enforce that requested path is within allowed (Desktop) dirs
    is_allowed = False
    for allowed_dir in allowed_dirs:
        abs_allowed_path = os.path.abspath(allowed_dir)
        if abs_requested_path.startswith(abs_allowed_path):
            is_allowed = True
            break
    
    if not is_allowed:
        return {
            "success": False,
            "error": f"Access denied. '{directory_path}' is not in allowed directories."
        }
    
    try:
        if not os.path.isdir(abs_requested_path):
            return {
                "success": False,
                "error": f"'{directory_path}' is not a valid directory."
            }
        
        contents = os.listdir(abs_requested_path)
        files = []
        directories = []
        pdf_files = []
        
        for item in contents:
            item_path = os.path.join(abs_requested_path, item)
            if os.path.isdir(item_path):
                directories.append(item)
            else:
                files.append(item)
                if item.lower().endswith('.pdf'):
                    pdf_files.append(item)
        
        return {
            "success": True,
            "path": abs_requested_path,
            "total_items": len(contents),
            "directories": sorted(directories),
            "files": sorted(files),
            "pdf_files": sorted(pdf_files),
            "directory_count": len(directories),
            "file_count": len(files),
            "pdf_count": len(pdf_files)
        }
    except PermissionError:
        return {
            "success": False,
            "error": f"Permission denied accessing '{directory_path}'"
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Error reading directory: {str(e)}"
        }

@mcp.tool()
def check_rag_storage(directory_path: str, ctx: Context | None = None) -> dict:
    """
    Get information about the storage in a directory.
    Shows if storage exists, metadata, and usage statistics.
    
    Args:
        directory_path: The directory to check for storage
    """
    allowed_dirs = get_allowed_dirs_from_context(ctx)
    
    if not allowed_dirs:
        return {
            "success": False,
            "error": "No directories configured for access."
        }
    
    abs_requested_path = os.path.abspath(directory_path)
    is_allowed = False
    for allowed_dir in allowed_dirs:
        abs_allowed_path = os.path.abspath(allowed_dir)
        if abs_requested_path.startswith(abs_allowed_path):
            is_allowed = True
            break
    
    if not is_allowed:
        return {
            "success": False,
            "error": f"Access denied. '{directory_path}' is not in allowed directories."
        }
    
    storage_root = os.path.join(abs_requested_path, STORAGE_FOLDER_NAME)
    
    if not os.path.exists(storage_root):
        return {
            "success": True,
            "exists": False,
            "message": "Storage not initialized in this directory",
            "hint": "Use initialize_rag_storage tool to create storage"
        }
    
    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        
        if not os.path.exists(metadata_path):
            return {
                "success": True,
                "exists": True,
                "storage_path": storage_root,
                "warning": "Storage folder exists but metadata is missing"
            }
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        total_size = 0
        for root, dirs, files in os.walk(storage_root):
            for file in files:
                file_path = os.path.join(root, file)
                total_size += os.path.getsize(file_path)
        
        return {
            "success": True,
            "exists": True,
            "storage_path": storage_root,
            "metadata": metadata,
            "size_bytes": total_size,
            "size_mb": round(total_size / (1024 * 1024), 2),
            "subdirectories": {
                "embeddings": os.path.join(storage_root, STORAGE_STRUCTURE["embeddings"]),
                "outputs": os.path.join(storage_root, STORAGE_STRUCTURE["outputs"]),
                "manim": os.path.join(storage_root, STORAGE_STRUCTURE["manim"])
            }
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Error reading storage info: {str(e)}"
        }
    
@mcp.tool("ingest_pdf")
def ingest_pdf(directory_path: str, file_path: str, title: str = None, skip_duplicate_check: bool = False, context: Context = None):
    """
    Ingest a PDF into the central RAG knowledge base.
    
    Args:
        directory_path: Directory where the PDF file is located
        file_path: PDF filename or path relative to directory_path
        title: Optional custom title
        skip_duplicate_check: Set True to force re-ingestion
    """
    
    allowed_dirs = get_allowed_dirs_from_context(context)
    if not allowed_dirs:
        return {
            "success": False,
            "error": "No directories configured for access."
        }
    
    abs_directory = os.path.abspath(directory_path)
    is_allowed = False
    for allowed_dir in allowed_dirs:
        abs_allowed_path = os.path.abspath(allowed_dir)
        if abs_directory.startswith(abs_allowed_path):
            is_allowed = True
            break
    
    if not is_allowed:
        return {
            "success": False,
            "error": f"Access denied to directory '{directory_path}'"
        }
    
    if not os.path.isabs(file_path):
        file_path = os.path.join(abs_directory, file_path)
    
    actual_path = None
    if os.path.exists(file_path):
        actual_path = file_path
    else:
        search_dir = abs_directory if os.path.isdir(file_path) else os.path.dirname(file_path)
        filename = os.path.basename(file_path)
        if os.path.exists(search_dir):
            matching_files = []
            for item in os.listdir(search_dir):
                if item.lower() == filename.lower() and item.lower().endswith('.pdf'):
                    matching_files.append(os.path.join(search_dir, item))
            
            if len(matching_files) == 1:
                actual_path = matching_files[0]
            elif len(matching_files) > 1:
                return {
                    "success": False,
                    "error": f"Multiple files match '{filename}' (case variations)",
                    "matching_files": [os.path.basename(f) for f in matching_files],
                    "tip": "Please specify the exact filename including case"
                }
    
    if not actual_path or not os.path.isfile(actual_path):
        return {
            "success": False,
            "error": f"File not found: {file_path}",
            "tip": "Use list_filesystem_contents to find the exact filename"
        }
    
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "success": False,
            "error": "Could not initialize storage"
        }
    
    if not skip_duplicate_check:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                documents = metadata.get("documents", [])
                file_basename_lower = os.path.basename(actual_path).lower()
                
                for doc in documents:
                    existing_file_lower = os.path.basename(doc.get("file_path", "")).lower()
                    
                    if existing_file_lower == file_basename_lower:
                        return {
                            "success": False,
                            "error": f"Document '{os.path.basename(actual_path)}' is already in the knowledge base",
                            "already_ingested": True,
                            "existing_document": doc,
                            "message": f"This document was ingested on {doc.get('ingested_at')} with {doc.get('chunks')} chunks",
                            "tip": "Use check_document_exists to verify"
                        }
            except Exception as e:
                print(f"Warning: Could not check for duplicates: {str(e)}")

    auto_title = os.path.basename(actual_path)
    if auto_title.lower().endswith('.pdf'):
        auto_title = auto_title[:-4]

    if title and title.strip():
        book_title = title.strip()
    else:
        book_title = auto_title

    if not book_title:
        book_title = "Untitled_Document"
    
    try:
        extracted_text = _extract_text_from_pdf(actual_path)
    except Exception as e:
        return {"success": False, "error": f"Error extracting text: {str(e)}"}
    
    if not extracted_text or len(extracted_text.strip()) < 10:
        return {"success": False, "error": "PDF is empty or unreadable"}
    
    chunk_size = 500
    overlap = 50
    chunks = _chunk_text(extracted_text, chunk_size, overlap)
    
    if len(chunks) == 0:
        return {"success": False, "error": "No chunks created from PDF"}
    
    try:
        embeddings = embeddings_model.encode(chunks).tolist()
    except Exception as e:
        return {"success": False, "error": f"Error creating embeddings: {str(e)}"}
    
    try:
        collection = get_chroma_collection(context)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ids = [f"{book_title}_{timestamp}_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "source": actual_path,
                "chunk_index": i,
                "title": book_title,
                "source_directory": abs_directory,
                "ingested_at": datetime.now().isoformat()
            } 
            for i in range(len(chunks))
        ]
        
        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )
    except Exception as e:
        return {"success": False, "error": f"Error storing in ChromaDB: {str(e)}"}
    
    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        metadata["total_documents"] = metadata.get("total_documents", 0) + 1
        metadata["total_chunks"] = metadata.get("total_chunks", 0) + len(chunks)
        metadata["last_updated"] = datetime.now().isoformat()
        
        if "documents" not in metadata:
            metadata["documents"] = []
        
        metadata["documents"].append({
            "title": book_title,
            "file_path": actual_path,
            "source_directory": abs_directory,
            "chunks": len(chunks),
            "ingested_at": datetime.now().isoformat()
        })
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    except Exception as e:
        print(f"Warning: Could not update metadata: {str(e)}")
    
    return {
        "success": True,
        "message": "PDF ingested successfully into central knowledge base!",
        "title": book_title,
        "file_path": actual_path,
        "chunks": len(chunks),
        "text_length": len(extracted_text),
        "central_storage_location": storage_root
    }


@mcp.tool("search_knowledge_base")
def search_knowledge_base(query: str, top_k: int = 5, context: Context = None):
    """
    Search the central knowledge base using semantic search.
    Searches across all ingested documents regardless of source directory.
    
    Args:
        query: The search query text
        top_k: Number of top results to return (default: 5)
    """
    
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "success": False,
            "error": "Could not access storage"
        }
    
    try:
        query_embedding = embeddings_model.encode(query).tolist()
    except Exception as e:
        return {
            "success": False,
            "error": f"Error creating query embedding: {str(e)}"
        }
    
    try:
        collection = get_chroma_collection(context)
        
        count = collection.count()
        if count == 0:
            return {
                "success": False,
                "error": "No documents in knowledge base. Please ingest some PDFs first."
            }
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count)
        )
    except Exception as e:
        return {
            "success": False,
            "error": f"ChromaDB query error: {str(e)}"
        }
    
    if not results["documents"] or len(results["documents"][0]) == 0:
        return {
            "success": True,
            "query": query,
            "results": [],
            "message": "No results found"
        }
    
    retrieved_chunks = []
    for i in range(len(results["documents"][0])):
        retrieved_chunks.append({
            "document": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "id": results["ids"][0][i],
            "distance": results["distances"][0][i] if "distances" in results else None
        })
    
    return {
        "success": True,
        "query": query,
        "top_k": top_k,
        "results_count": len(retrieved_chunks),
        "results": retrieved_chunks
    }

@mcp.tool("list_knowledge_base_documents")
def list_knowledge_base_documents(context: Context = None):
    """
    List all PDF documents ingested into the central knowledge base.
    Shows documents from all accessible directories.
    """
    
    storage_root = ensure_storage_exists(context)
    
    if not storage_root:
        return {
            "success": False,
            "error": "Could not access storage"
        }
    
    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        documents = metadata.get("documents", [])
        
        return {
            "success": True,
            "storage_location": storage_root,
            "total_documents": len(documents),
            "total_chunks": metadata.get("total_chunks", 0),
            "documents": documents,
            "storage_created": metadata.get("created_at"),
            "last_updated": metadata.get("last_updated")
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error reading knowledge base: {str(e)}"
        }


@mcp.tool("check_document_exists")
def check_document_exists(file_name: str, context: Context = None):
    """
    Check if a document exists in the central knowledge base.
    Case-insensitive matching.
    
    Args:
        file_name: Name of the file to check (e.g., 'document.pdf' or 'Document')
    """
    
    storage_root = ensure_storage_exists(context)
    
    if not storage_root:
        return {
            "success": False,
            "error": "Could not access storage"
        }
    
    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        documents = metadata.get("documents", [])
        
        if len(documents) == 0:
            return {
                "success": True,
                "exists": False,
                "message": "No documents in knowledge base yet"
            }
        
        # Normalize for case-insensitive comparison
        file_name_normalized = file_name.strip().lower()
        if not file_name_normalized.endswith('.pdf'):
            file_name_normalized += '.pdf'
        file_name_without_ext = file_name_normalized.replace('.pdf', '')
        
        matching_docs = []
        for doc in documents:
            doc_filename = os.path.basename(doc.get("file_path", "")).lower()
            doc_title = str(doc.get("title", "")).lower()
            
            # Match on filename or title (case-insensitive)
            if (doc_filename == file_name_normalized or 
                doc_title == file_name_without_ext):
                matching_docs.append(doc)
        
        if len(matching_docs) > 0:
            return {
                "success": True,
                "exists": True,
                "documents": matching_docs,
                "count": len(matching_docs),
                "message": f"Found {len(matching_docs)} document(s) matching '{file_name}'"
            }
        
        return {
            "success": True,
            "exists": False,
            "message": f"'{file_name}' not found in knowledge base"
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error checking document: {str(e)}"
        }

    
@mcp.tool("remove_document_from_knowledge_base")
def remove_document_from_knowledge_base(file_name: str, context: Context = None):
    """
    Remove a document from the central knowledge base.
    Deletes chunks from vector database and metadata entry.
    Original PDF file on filesystem is NOT deleted.
    
    Args:
        file_name: Name of the document to remove (e.g., 'my_document.pdf')
    """
    
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "success": False,
            "error": "Could not access storage"
        }
    
    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        
        if not os.path.exists(metadata_path):
            return {
                "success": False,
                "error": "No knowledge base found"
            }
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        documents = metadata.get("documents", [])
        
        file_name_normalized = file_name.strip().lower()
        if not file_name_normalized.endswith('.pdf'):
            file_name_normalized += '.pdf'
        file_name_without_ext = file_name_normalized.replace('.pdf', '')
        
        documents_to_remove = []
        remaining_documents = []
        
        for doc in documents:
            doc_filename = os.path.basename(doc.get("file_path", "")).lower()
            doc_title = str(doc.get("title", "")).lower()
            
            if (doc_filename == file_name_normalized or 
                doc_title == file_name_without_ext):
                documents_to_remove.append(doc)
            else:
                remaining_documents.append(doc)

            

        
        if len(documents_to_remove) == 0:
            return {
                "success": False,
                "error": f"Document '{file_name}' not found in knowledge base",
                "available_documents": [doc.get("title") for doc in documents]
            }
        
        try:
            collection = get_chroma_collection(context)
            
            ids_to_delete = []
            for doc in documents_to_remove:
                title = doc.get("title", "")
                all_ids = collection.get()["ids"]
                for id in all_ids:
                    if id.startswith(f"{title}_"):
                        ids_to_delete.append(id)
            
            if ids_to_delete:
                collection.delete(ids=ids_to_delete)
        
        except Exception as e:
            return {
                "success": False,
                "error": f"Error removing from vector database: {str(e)}"
            }
        
        chunks_removed = sum(doc.get("chunks", 0) for doc in documents_to_remove)
        metadata["documents"] = remaining_documents
        metadata["total_documents"] = len(remaining_documents)
        metadata["total_chunks"] = metadata.get("total_chunks", 0) - chunks_removed
        metadata["last_updated"] = datetime.now().isoformat()
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return {
            "success": True,
            "message": f"Successfully removed {len(documents_to_remove)} document(s)",
            "removed_documents": documents_to_remove,
            "chunks_removed": chunks_removed,
            "remaining_documents": len(remaining_documents),
            "remaining_chunks": metadata["total_chunks"]
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error removing document: {str(e)}"
        }

#------------ TEACHER COMPONENTS ------------------
@mcp.tool("generate_study_plan")
def generate_study_plan(topic: str, study_time_days: int = 7, context: Context = None):
    """
    Generate a personalized study plan for a topic based on knowledge base content.
    Creates a day-by-day schedule with clear learning objectives.
    
    Args:
        topic: The topic to create a study plan for
        study_time_days: Number of days available for study (default: 7, max: 30)
    
    Returns:
        Structured day-by-day study plan
    """
    
    if study_time_days < 1:
        study_time_days = 1
    if study_time_days > 30:
        study_time_days = 30
    
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "success": False,
            "error": "Could not access storage"
        }
    
    try:
        # Get available documents
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        documents = metadata.get("documents", [])
        
        if len(documents) == 0:
            return {
                "success": False,
                "error": "Knowledge base is empty. Please ingest documents first."
            }
        
        # Search for relevant content
        collection = get_chroma_collection(context)
        query_embedding = embeddings_model.encode(topic).tolist()
        
        count = collection.count()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(10, count)
        )
        
        if not results["documents"] or len(results["documents"][0]) == 0:
            return {
                "success": False,
                "error": f"No relevant information found for topic '{topic}' in knowledge base."
            }
        
        # Get context and source docs
        context_text = "\n\n".join(results["documents"][0][:6])
        relevant_docs = list(set([meta.get("title", "Unknown") for meta in results["metadatas"][0]]))
        doc_titles = [doc.get("title", "Unknown") for doc in documents]
        
        prompt = f"""You are an expert teacher creating a personalized study plan.

Topic: {topic}
Available Study Time: {study_time_days} days
Available Documents: {', '.join(doc_titles)}

Relevant Content from Knowledge Base:
{context_text}

Task: Create a realistic {study_time_days}-day study plan for learning about {topic}.

Requirements:
- Day-by-day breakdown with clear daily objectives
- Progressive structure (foundational → intermediate → advanced)
- Specific topics to cover each day (based on KB content)
- Realistic time estimates per day (1-3 hours)
- Mix of activities: reading, understanding, practice
- Reference specific documents when relevant

Format each day as:
**Day X: [Clear Objective]**
- Topics: [Specific topics from KB]
- Activities: [What to do]
- Time: [Hours needed]
- Focus: [Key learning goal]

Create an effective, achievable study plan:"""
        
        teacher_llm = ChatOllama(model="llama3.2:3b", temperature=0.7)
        response = teacher_llm.invoke(prompt)
        
        return {
            "success": True,
            "topic": topic,
            "duration_days": study_time_days,
            "study_plan": response.content,
            "relevant_documents": relevant_docs,
            "total_documents_available": len(documents)
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error generating study plan: {str(e)}"
        }

@mcp.tool("summarize_document")
def summarize_document(file_name: str, length: str = "medium", context: Context = None):
    """
    Generate a summary of a specific document from the knowledge base.
    
    Args:
        file_name: Name of the document to summarize (e.g., 'document.pdf' or 'document')
        length: Summary length - "short" (3-5 sentences), "medium" (1 paragraph), "long" (2-3 paragraphs)
    
    Returns:
        Summary of the document at specified length
    """
    
    if length not in ["short", "medium", "long"]:
        length = "medium"
    
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "success": False,
            "error": "Could not access storage"
        }
    
    try:
        # Find document in metadata
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        documents = metadata.get("documents", [])
        
        # Normalize filename
        file_name_normalized = file_name.strip().lower()
        if not file_name_normalized.endswith('.pdf'):
            file_name_normalized += '.pdf'
        file_name_without_ext = file_name_normalized.replace('.pdf', '')
        
        # Find matching document
        target_doc = None
        for doc in documents:
            doc_filename = os.path.basename(doc.get("file_path", "")).lower()
            doc_title = str(doc.get("title", "")).lower()
            
            if doc_filename == file_name_normalized or doc_title == file_name_without_ext:
                target_doc = doc
                break
        
        if not target_doc:
            return {
                "success": False,
                "error": f"Document '{file_name}' not found in knowledge base",
                "available_documents": [os.path.basename(d.get("file_path", "")) for d in documents]
            }
        
        # Get all chunks for this document
        collection = get_chroma_collection(context)
        title = target_doc.get("title", "")
        
        # Query for chunks with matching title
        all_data = collection.get()
        doc_chunks = []
        
        for i, metadata_item in enumerate(all_data["metadatas"]):
            if metadata_item.get("title", "") == title:
                doc_chunks.append(all_data["documents"][i])
        
        if not doc_chunks:
            return {
                "success": False,
                "error": "No content found for this document"
            }
        
        # Combine chunks (truncate if too long for LLM context)
        full_text = " ".join(doc_chunks)
        
        # Truncate to avoid context window issues (8000 chars ~ 2000 tokens)
        if len(full_text) > 8000:
            print(f"[WARNING] Document text is {len(full_text)} chars, truncating to 8000")
            full_text = full_text[:8000]
        
        # Length-specific instructions
        length_instructions = {
            "short": "Provide a brief summary in 3-5 sentences highlighting only the main points.",
            "medium": "Provide a paragraph summary covering the key topics and main ideas.",
            "long": "Provide a comprehensive summary in 2-3 paragraphs covering main topics, key points, and important details."
        }
        
        prompt = f"""You are a teacher creating a summary of a document for students.

Document title: {target_doc.get('title')}

Document content:
{full_text}

Instructions: {length_instructions[length]}
Focus on the most important information that a student needs to know.

Summary:"""
        
        teacher_llm = ChatOllama(model="llama3.2:3b", temperature=0.5)
        response = teacher_llm.invoke(prompt)
        
        return {
            "success": True,
            "document_title": target_doc.get("title"),
            "file_path": target_doc.get("file_path"),
            "summary_length": length,
            "summary": response.content,
            "total_chunks": len(doc_chunks),
            "ingested_at": target_doc.get("ingested_at")
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error summarizing document: {str(e)}"
        }


@mcp.tool("explain_concept")
def explain_concept(concept: str, difficulty_level: str = "intermediate", context: Context = None):
    """
    Get a detailed explanation of a specific concept found in the knowledge base.
    The teacher will explain the concept at the appropriate difficulty level.
    
    Args:
        concept: The concept to explain (e.g., "transformers", "CNN", "chest X-ray analysis")
        difficulty_level: Explanation level - "beginner", "intermediate", or "advanced" (default: "intermediate")
    
    Returns:
        Detailed explanation tailored to the difficulty level
    """
    
    if difficulty_level not in ["beginner", "intermediate", "advanced"]:
        difficulty_level = "intermediate"
    
    try:
        collection = get_chroma_collection(context)
        
        count = collection.count()
        if count == 0:
            return {
                "success": False,
                "error": "Knowledge base is empty. Please ingest some documents first."
            }
        
        # Search for concept in KB
        query_embedding = embeddings_model.encode(concept).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(5, count)
        )
        
        if not results["documents"] or len(results["documents"][0]) == 0:
            return {
                "success": False,
                "error": f"No information found about '{concept}' in the knowledge base."
            }
        
        context_text = "\n\n".join(results["documents"][0])
        source_docs = list(set([meta.get("title", "Unknown") for meta in results["metadatas"][0]]))
        
        # Level-specific teaching approach
        level_instructions = {
            "beginner": "Explain in very simple terms suitable for someone with no background. Use everyday analogies and avoid technical jargon. Break down complex ideas step by step.",
            "intermediate": "Provide a clear explanation using standard terminology. Assume basic familiarity with the subject. Include key technical terms but explain them.",
            "advanced": "Provide an in-depth technical explanation. Use proper terminology, discuss nuances, advanced aspects, and implications. Assume strong background knowledge."
        }
        
        prompt = f"""You are an expert teacher explaining a concept to a {difficulty_level} level student.

Knowledge Base Content about "{concept}":
{context_text}

Concept to Explain: {concept}
Student Level: {difficulty_level}

Instructions: {level_instructions[difficulty_level]}

Teaching Structure:
1. Definition/Overview
2. Key Points (2-3 main ideas)
3. Example or Application (if relevant)
4. Connection to broader context (if helpful)

Base your explanation on the knowledge base content but use your teaching expertise to make it clear and educational.

Explanation:"""
        
        teacher_llm = ChatOllama(model="llama3.2:3b", temperature=0.7)
        response = teacher_llm.invoke(prompt)
        
        return {
            "success": True,
            "concept": concept,
            "difficulty_level": difficulty_level,
            "explanation": response.content,
            "sources_used": len(results["documents"][0]),
            "source_documents": source_docs
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error explaining concept: {str(e)}"
        }

@mcp.tool("ask_teacher")
def ask_teacher(question: str, detail_level: str = "detailed", context: Context = None):
    """
    Ask the teacher a question about topics in the knowledge base. The teacher will search
    the knowledge base for relevant information and provide an educational answer combining
    document content with teaching expertise.
    
    Args:
        question: The question to ask the teacher
        detail_level: Level of detail - "brief", "detailed", or "comprehensive" (default: "detailed")
    
    Returns:
        Educational answer based on knowledge base content and teaching knowledge
    """
    
    if detail_level not in ["brief", "detailed", "comprehensive"]:
        detail_level = "detailed"
    
    try:
        collection = get_chroma_collection(context)
        
        count = collection.count()
        if count == 0:
            return {
                "success": False,
                "error": "Knowledge base is empty. Please ingest some documents first."
            }
        
        # Search knowledge base
        query_embedding = embeddings_model.encode(question).tolist()
        
        num_results = 3 if detail_level == "brief" else 5 if detail_level == "detailed" else 8
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(num_results, count)
        )
        
        if not results["documents"] or len(results["documents"][0]) == 0:
            return {
                "success": False,
                "error": "No relevant information found in knowledge base for this question."
            }
        
        # Get context from KB
        context_text = "\n\n".join(results["documents"][0])
        
        # Get source documents
        source_docs = list(set([meta.get("title", "Unknown") for meta in results["metadatas"][0]]))
        
        detail_instructions = {
            "brief": "Provide a concise 1-2 sentence answer focusing on the key point.",
            "detailed": "Provide a clear, well-explained answer in 1-2 paragraphs with key details.",
            "comprehensive": "Provide a thorough, detailed explanation with examples, context, and implications. Use multiple paragraphs."
        }
        
        prompt = f"""You are an expert teacher answering a student's question. You have access to relevant content from the knowledge base.

Knowledge Base Content:
{context_text}

Student's Question: {question}

Instructions: {detail_instructions[detail_level]}

Teaching Guidelines:
- Use the knowledge base content as your PRIMARY source
- Explain concepts clearly using educational language
- Add helpful context or examples to aid understanding
- If the KB content is technical, explain it in accessible terms
- You may use your general teaching knowledge to clarify or explain, but base your answer on the KB content

Answer:"""
        
        teacher_llm = ChatOllama(model="llama3.2:3b", temperature=0.7)
        response = teacher_llm.invoke(prompt)
        
        return {
            "success": True,
            "question": question,
            "answer": response.content,
            "detail_level": detail_level,
            "sources_used": len(results["documents"][0]),
            "source_documents": source_docs
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error processing question: {str(e)}"
        }

@mcp.tool("extract_topics")
def extract_topics(max_topics: int = 10, context: Context = None):
    """
    Automatically extract main topics and concepts from all documents in the knowledge base.
    Useful for understanding what subjects are covered.
    
    Args:
        max_topics: Maximum number of topics to extract (default: 10)
    """
    
    if max_topics < 1 or max_topics > 20:
        max_topics = 10
    
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "success": False,
            "error": "Could not access storage"
        }
    
    try:
        # Get all documents
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        documents = metadata.get("documents", [])
        
        if len(documents) == 0:
            return {
                "success": False,
                "error": "Knowledge base is empty. Please ingest documents first."
            }
        
        # Get sample chunks from all documents
        collection = get_chroma_collection(context)
        all_data = collection.get()
        
        if not all_data["documents"]:
            return {
                "success": False,
                "error": "No content found in knowledge base"
            }
        
        # Sample chunks for topic extraction (use first 20 chunks or all if less)
        sample_size = min(20, len(all_data["documents"]))
        sampled_chunks = all_data["documents"][:sample_size]
        combined_text = " ".join(sampled_chunks)
        
        # Get document titles for context
        doc_titles = [doc.get("title", "Unknown") for doc in documents]
        
        prompt = f"""You are an expert at analyzing educational content and extracting key topics.

Documents in knowledge base: {', '.join(doc_titles)}

Sample content from knowledge base:
{combined_text[:3000]}

Task: Extract the {max_topics} main topics/concepts covered in this knowledge base.

Requirements:
- List specific topics, not generic categories
- Focus on subjects that students would actually study
- Each topic should be 2-5 words
- Order by importance/frequency

Format as a numbered list:
1. [Topic name]
2. [Topic name]
...

Topics:"""
        
        teacher_llm = ChatOllama(model="llama3.2:3b", temperature=0.3)
        response = teacher_llm.invoke(prompt)
        
        # Parse topics from response
        topics_text = response.content.strip()
        topics_lines = [line.strip() for line in topics_text.split('\n') if line.strip()]
        
        # Extract just the topic names (remove numbering)
        topics = []
        for line in topics_lines:
            # Remove leading numbers, dots, dashes
            clean_topic = line.lstrip('0123456789.-) ').strip()
            if clean_topic:
                topics.append(clean_topic)
        
        return {
            "success": True,
            "total_topics_extracted": len(topics),
            "topics": topics[:max_topics],
            "source_documents": doc_titles,
            "total_documents_analyzed": len(documents),
            "sample_size": sample_size
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error extracting topics: {str(e)}"
        }
#------------ RESOURCES ----------------

@mcp.resource("kb://documents/{list}")
def documents_list(list: str, ctx: Context | None = None) -> dict:
    """
    List all documents in the knowledge base.
    Includes title, file_path, chunks, ingested_at, source_directory.
    """
    storage_root = ensure_storage_exists(ctx)
    if not storage_root:
        return {"error": "Could not access storage"}

    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        documents = metadata.get("documents", [])
        return {
            "total_documents": len(documents),
            "documents": [
                {
                    "title": doc.get("title"),
                    "file_path": doc.get("file_path"),
                    "chunks": doc.get("chunks"),
                    "ingested_at": doc.get("ingested_at"),
                    "source_directory": doc.get("source_directory"),
                }
                for doc in documents
            ],
        }
    except Exception as e:
        return {"error": f"Error reading documents: {str(e)}"}

@mcp.resource("kb://directories/{accessible}")
def accessible_directories(accessible: str, ctx: Context | None = None) -> dict:
    """
    List all accessible filesystem directories.
    Each entry includes path, exists, accessible, and optional error.
    """
    allowed_dirs = get_allowed_dirs_from_context(ctx)
    directories_info = []
    
    for directory in allowed_dirs:
        try:
            abs_path = os.path.abspath(directory)
            if os.path.isdir(abs_path):
                directories_info.append({
                    "path": abs_path,
                    "exists": True,
                    "accessible": True,
                })
            else:
                directories_info.append({
                    "path": abs_path,
                    "exists": False,
                    "accessible": False,
                })
        except Exception as e:
            directories_info.append({
                "path": abs_path,
                "accessible": False,
                "error": str(e),
            })

    return {
        "total_directories": len(directories_info),
        "directories": directories_info,
    }

@mcp.resource("kb://stats/{overview}")
def kb_stats_overview(overview: str, ctx: Context | None = None) -> dict:
    """
    Knowledge base statistics and overview.
    Includes document/chunk counts, embedding stats, and storage size.
    """
    storage_root = ensure_storage_exists(ctx)
    if not storage_root:
        return {"error": "Could not access storage"}

    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        # storage size
        total_size = 0
        for root, dirs, files in os.walk(storage_root):
            for file in files:
                file_path = os.path.join(root, file)
                total_size += os.path.getsize(file_path)

        # ChromaDB stats
        try:
            collection = get_chroma_collection(ctx)
            total_embeddings = collection.count()
        except Exception:
            total_embeddings = 0

        return {
            "storage_location": storage_root,
            "total_documents": metadata.get("total_documents", 0),
            "total_chunks": metadata.get("total_chunks", 0),
            "total_embeddings": total_embeddings,
            "storage_size_bytes": total_size,
            "storage_size_mb": round(total_size / (1024 * 1024), 2),
            "embedding_model": {
                "name": "all-MiniLM-L6-v2",
                "dimension": 384,
                "type": "sentence-transformers",
                "provider": "HuggingFace",
            },
            "created_at": metadata.get("created_at"),
            "last_updated": metadata.get("last_updated"),
        }
    except Exception as e:
        return {"error": f"Error getting statistics: {str(e)}"}

@mcp.resource("kb://topics/{extracted}")
def extracted_topics(extracted: str, ctx: Context | None = None) -> dict:
    """
    Auto-extracted main topics from the knowledge base.
    Uses sample chunks + an LLM to infer top topics.
    """
    storage_root = ensure_storage_exists(ctx)
    if not storage_root:
        return {"error": "Could not access storage"}

    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        documents = metadata.get("documents", [])
        if len(documents) == 0:
            return {
                "total_topics": 0,
                "topics": [],
                "message": "Knowledge base is empty"
            }

        collection = get_chroma_collection(ctx)
        all_data = collection.get()

        if not all_data["documents"]:
            return {
                "total_topics": 0,
                "topics": [],
                "message": "No content in knowledge base"
            }

        # sample chunks
        sample_size = min(20, len(all_data["documents"]))
        sampled_chunks = all_data["documents"][:sample_size]
        combined_text = " ".join(sampled_chunks)

        if len(combined_text) > 3000:
            combined_text = combined_text[:3000]

        doc_titles = [doc.get("title", "Unknown") for doc in documents]

        prompt = f"""Extract the 10 main topics/concepts from this knowledge base.

Documents: {', '.join(doc_titles)}

Sample content:
{combined_text}

List only the topic names, one per line, numbered 1-10.
Focus on specific subjects that students would study.

Topics:"""

        teacher_llm = ChatOllama(model="llama3.2:3b", temperature=0.3)
        response = teacher_llm.invoke(prompt)

        topics_text = response.content.strip()
        topics_lines = [line.strip() for line in topics_text.split("\n") if line.strip()]

        topics = []
        for line in topics_lines:
            clean_topic = line.lstrip("0123456789.-) ").strip()
            if clean_topic:
                topics.append(clean_topic)

        return {
            "total_topics": len(topics[:10]),
            "topics": topics[:10],
            "source_documents": doc_titles,
            "sample_size": sample_size,
        }
    except Exception as e:
        return {"error": f"Error extracting topics: {str(e)}"}


#------------ PROMPTS -----------------


@mcp.prompt()
def ask_teacher_question(
    question: str,
    detail_level: str = "detailed",
    context: str = "",
    detail_instructions: str = "",
) -> str:
    """
    Ask the teacher a question about topics in the knowledge base.
    Uses KB context plus a requested detail level (brief, detailed, comprehensive).
    """
    return f"""You are a knowledgeable and patient teacher. A student has asked you a question.

Context from knowledge base:
{context}

Student's question: {question}

Instructions: {detail_instructions}

Teaching Guidelines:
- Use the knowledge base content as your PRIMARY source
- Explain concepts clearly using educational language
- Add helpful context or examples to aid understanding
- If the KB content is technical, explain it in accessible terms
- You may use your general teaching knowledge to clarify or explain, but base your answer on the KB content

Answer:"""



@mcp.prompt()
def explain_concept(
    concept: str,
    level: str = "beginner",
    context: str = "",
) -> str:
    """
    Explain a concept at a chosen level (beginner, intermediate, expert).
    Uses different tone and detail based on the selected level.
    """

    level_instructions = {
        "beginner": (
            "Explain in very simple terms suitable for someone with no background. "
            "Use everyday analogies and avoid technical jargon. "
            "Break down complex ideas step by step."
        ),
        "intermediate": (
            "Assume some background knowledge. Use technical terms but briefly explain them. "
            "Provide a mix of intuition and formal ideas with a few concrete examples."
        ),
        "expert": (
            "Assume strong background knowledge. Use precise technical language, "
            "focus on nuances, edge cases, and deeper reasoning."
        ),
    }

    # Fallback to beginner if unknown level
    instructions = level_instructions.get(level, level_instructions["beginner"])

    return f"""You are an expert teacher explaining a concept.

Knowledge Base Content about "{concept}":
{context}

Concept to Explain: {concept}
Student Level: {level}

Instructions: {instructions}

Teaching Structure:
1. Definition/Overview
2. Key Points (2-4 main ideas)
3. Real-world Example or Analogy (adapted to the chosen level)
4. Why it matters
5. Optional: Common misconceptions at this level

Base your explanation on the knowledge base content but use your teaching expertise to match the student's level.

Explanation:"""


@mcp.prompt()
def study_plan(
    topic: str,
    study_time_days: int = 7,
    available_documents: str = "",
    context: str = "",
) -> str:
    """
    Generate a personalized, day-by-day study plan for a topic.
    Creates realistic schedules based on available time and KB content.
    """
    return f"""You are an expert teacher creating a personalized study plan.

Topic: {topic}
Available Study Time: {study_time_days} days
Available Documents: {available_documents}

Relevant Content from Knowledge Base:
{context}

Task: Create a realistic {study_time_days}-day study plan for learning about {topic}.

Requirements:
- Day-by-day breakdown with clear daily objectives
- Progressive structure (foundational → intermediate → advanced)
- Specific topics to cover each day (based on KB content)
- Realistic time estimates per day (1-3 hours)
- Mix of activities: reading, understanding, practice
- Reference specific documents when relevant

Format each day as:
**Day X: [Clear Objective]**
- Topics: [Specific topics from KB]
- Activities: [What to do]
- Time: [Hours needed]
- Focus: [Key learning goal]

Create an effective, achievable study plan:"""


@mcp.prompt()
def summarize_document(
    document_name: str,
    document_content: str,
    length: str = "medium",
    length_instructions: str = "",
) -> str:
    """
    Generate a summary of a document from the knowledge base.
    Supports different summary lengths: short, medium, or long.
    """
    return f"""You are a teacher creating a summary of a document for students.

Document title: {document_name}

Document content:
{document_content}

Instructions: {length_instructions}
Focus on the most important information that a student needs to know.

Summary:"""











# Add this at the bottom of your server main.py temporarily
if __name__ == "__main__":
    mcp.run()

