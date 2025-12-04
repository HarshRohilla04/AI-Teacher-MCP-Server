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


mcp = FastMCP("test-server")

# --------Global storage configuration------------

CENTRAL_STORAGE_DIR = None  # Will be set dynamically
STORAGE_FOLDER_NAME = ".mcp_central_storage"
STORAGE_STRUCTURE = {
    "embeddings": "embeddings",
    "outputs": "outputs",
    "manim": "outputs/manim",
    "metadata": "metadata.json"
}


embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')


#------- HELPER FUNCTION ------------
def get_central_storage_location(context: Context):
    """
    Get the central storage location. Uses Desktop from accessible directories.
    Returns absolute path to central storage folder.
    """
    global CENTRAL_STORAGE_DIR
    
    if CENTRAL_STORAGE_DIR:
        return CENTRAL_STORAGE_DIR
    
    allowed_dirs = get_allowed_dirs_from_context(context)
    
    # Find Desktop directory
    for directory in allowed_dirs:
        abs_path = os.path.abspath(directory)
        if "Desktop" in abs_path or "desktop" in abs_path:
            CENTRAL_STORAGE_DIR = os.path.join(abs_path, STORAGE_FOLDER_NAME)
            return CENTRAL_STORAGE_DIR
    
    # Fallback: use first accessible directory
    if allowed_dirs:
        CENTRAL_STORAGE_DIR = os.path.join(os.path.abspath(allowed_dirs[0]), STORAGE_FOLDER_NAME)
        return CENTRAL_STORAGE_DIR
    
    return None

def ensure_storage_exists(context: Context):
    """
    Ensure central storage exists. Creates it if needed.
    Returns path to central storage or None if failed.
    """
    try:
        storage_root = get_central_storage_location(context)
        
        if not storage_root:
            return None
        
        if os.path.exists(storage_root):
            return storage_root
        
        # Create storage structure
        os.makedirs(storage_root, exist_ok=True)
        os.makedirs(os.path.join(storage_root, STORAGE_STRUCTURE["embeddings"]), exist_ok=True)
        os.makedirs(os.path.join(storage_root, STORAGE_STRUCTURE["outputs"]), exist_ok=True)
        os.makedirs(os.path.join(storage_root, STORAGE_STRUCTURE["manim"]), exist_ok=True)
        
        # Create metadata
        metadata = {
            "created_at": datetime.now().isoformat(),
            "version": "1.0",
            "storage_location": storage_root,
            "structure": STORAGE_STRUCTURE,
            "total_documents": 0,
            "total_chunks": 0,
            "last_updated": datetime.now().isoformat(),
            "documents": []
        }
        
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Create .gitignore
        gitignore_path = os.path.join(storage_root, ".gitignore")
        with open(gitignore_path, 'w') as f:
            f.write("# MCP Central Storage\n*\n!.gitignore\n!metadata.json\n")
        
        return storage_root
        
    except Exception as e:
        print(f"Failed to ensure storage exists: {str(e)}")
        return None

def get_allowed_directories():
    """Get allowed directories from command-line args (for stdio)"""
    allowed_dirs = []
    i = 0
    while i < len(sys.argv):
        if sys.argv[i] == "--allowed-dir" and i + 1 < len(sys.argv):
            allowed_dirs.append(sys.argv[i + 1])
            i += 2
        else:
            i += 1
    
    return allowed_dirs


def get_allowed_dirs_from_context(context: Context):
    """Helper to get allowed directories from either CLI args or HTTP headers"""
    allowed_dirs = ALLOWED_DIRECTORIES.copy()
    if context.request_context and context.request_context.request:
        headers_dirs = context.request_context.request.headers.get("allowed-dirs")
        if headers_dirs:
            allowed_dirs = headers_dirs.split(";")
    return allowed_dirs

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
ALLOWED_DIRECTORIES = get_allowed_directories()


@mcp.tool("list_accessible_directories")
def list_accessible_directories(context: Context):
    """List all root directories that the server has permission to access.
    This shows which directories are configured and accessible, but does NOT show their contents.
    Use show_content_dir to see files inside a directory."""
    
    allowed_dirs = get_allowed_dirs_from_context(context)
    
    if not allowed_dirs:
        return {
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
    
    return directories_info


@mcp.tool("list_filesystem_contents")
def list_filesystem_contents(directory_path: str, context: Context):
    """Show the files and subdirectories inside a specific directory.
    Use this tool to see what files (including PDFs) are in a directory.
    
    Args:
        directory_path: The full path of the directory to show contents for (e.g., 'C:/Users/Harsh/Desktop')
    """
    
    allowed_dirs = get_allowed_dirs_from_context(context)
    
    if not allowed_dirs:
        return {
            "error": "No directories configured for access. Use --allowed-dir flag or allowed-dirs header."
        }
    
    # Check if the requested directory is within allowed directories
    abs_requested_path = os.path.abspath(directory_path)
    
    is_allowed = False
    for allowed_dir in allowed_dirs:
        abs_allowed_path = os.path.abspath(allowed_dir)
        if abs_requested_path.startswith(abs_allowed_path):
            is_allowed = True
            break
    
    if not is_allowed:
        return {
            "error": f"Access denied. '{directory_path}' is not in the list of allowed directories.",
            "allowed_directories": allowed_dirs
        }
    
    try:
        if not os.path.isdir(abs_requested_path):
            return {
                "error": f"'{directory_path}' is not a valid directory."
            }
        
        contents = os.listdir(abs_requested_path)
        
        # Categorize contents into files and directories
        files = []
        directories = []
        pdf_files = []  # Specifically track PDFs
        
        for item in contents:
            item_path = os.path.join(abs_requested_path, item)
            if os.path.isdir(item_path):
                directories.append(item)
            else:
                files.append(item)
                # Check if it's a PDF
                if item.lower().endswith('.pdf'):
                    pdf_files.append(item)
        
        return {
            "path": abs_requested_path,
            "total_items": len(contents),
            "directories": sorted(directories),
            "files": sorted(files),
            "pdf_files": sorted(pdf_files),  # ← ADD THIS
            "directory_count": len(directories),
            "file_count": len(files),
            "pdf_count": len(pdf_files)  # ← ADD THIS
        }
        
    except PermissionError:
        return {
            "error": f"Permission denied when accessing '{directory_path}'"
        }
    except Exception as e:
        return {
            "error": f"Error reading directory: {str(e)}"
        }
    


@mcp.tool("get_storage_info")
def get_storage_info(directory_path: str, context: Context):
    """
    Get information about the storage in a directory.
    Shows if storage exists, its metadata, and usage statistics.
    
    Args:
        directory_path: The directory to check for storage
    """
    
    allowed_dirs = get_allowed_dirs_from_context(context)
    
    if not allowed_dirs:
        return {
            "success": False,
            "error": "No directories configured for access."
        }
    
    # Verify access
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
            "hint": "Use init_storage tool to create storage"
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
        
        # Calculate storage size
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

@mcp.resource("kb://documents/list")
def get_documents_list(context: Context = None):
    """
    Resource: List of all documents in the knowledge base.
    Returns document metadata including titles, paths, chunks, and ingestion dates.
    """
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "error": "Could not access storage"
        }
    
    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        documents = metadata.get("documents", [])
        
        return {
            "uri": "kb://documents/list",
            "mimeType": "application/json",
            "text": json.dumps({
                "total_documents": len(documents),
                "documents": [
                    {
                        "title": doc.get("title"),
                        "file_path": doc.get("file_path"),
                        "chunks": doc.get("chunks"),
                        "ingested_at": doc.get("ingested_at"),
                        "source_directory": doc.get("source_directory")
                    }
                    for doc in documents
                ]
            }, indent=2)
        }
    except Exception as e:
        return {
            "error": f"Error reading documents: {str(e)}"
        }


@mcp.resource("kb://directories/accessible")
def get_accessible_dirs(context: Context = None):
    """
    Resource: All accessible filesystem directories.
    Returns list of directories the server has permission to access.
    """
    allowed_dirs = get_allowed_dirs_from_context(context)
    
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
                    "accessible": False
                })
        except Exception as e:
            directories_info.append({
                "path": abs_path,
                "accessible": False,
                "error": str(e)
            })
    
    return {
        "uri": "kb://directories/accessible",
        "mimeType": "application/json",
        "text": json.dumps({
            "total_directories": len(directories_info),
            "directories": directories_info
        }, indent=2)
    }


@mcp.resource("kb://stats/overview")
def get_kb_stats(context: Context = None):
    """
    Resource: Knowledge base statistics and overview.
    Returns comprehensive stats including document count, storage size, and embedding model info.
    """
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "error": "Could not access storage"
        }
    
    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Calculate storage size
        total_size = 0
        for root, dirs, files in os.walk(storage_root):
            for file in files:
                file_path = os.path.join(root, file)
                total_size += os.path.getsize(file_path)
        
        # Get ChromaDB stats
        try:
            collection = get_chroma_collection(context)
            total_embeddings = collection.count()
        except:
            total_embeddings = 0
        
        return {
            "uri": "kb://stats/overview",
            "mimeType": "application/json",
            "text": json.dumps({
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
                    "provider": "HuggingFace"
                },
                "created_at": metadata.get("created_at"),
                "last_updated": metadata.get("last_updated")
            }, indent=2)
        }
    except Exception as e:
        return {
            "error": f"Error getting statistics: {str(e)}"
        }


@mcp.resource("kb://topics/extracted")
def get_extracted_topics(context: Context = None):
    """
    Resource: Auto-extracted topics from knowledge base.
    Returns list of main topics/concepts found in all documents.
    """
    storage_root = ensure_storage_exists(context)
    if not storage_root:
        return {
            "error": "Could not access storage"
        }
    
    try:
        metadata_path = os.path.join(storage_root, STORAGE_STRUCTURE["metadata"])
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        documents = metadata.get("documents", [])
        
        if len(documents) == 0:
            return {
                "uri": "kb://topics/extracted",
                "mimeType": "application/json",
                "text": json.dumps({
                    "total_topics": 0,
                    "topics": [],
                    "message": "Knowledge base is empty"
                }, indent=2)
            }
        
        # Get sample chunks
        collection = get_chroma_collection(context)
        all_data = collection.get()
        
        if not all_data["documents"]:
            return {
                "uri": "kb://topics/extracted",
                "mimeType": "application/json",
                "text": json.dumps({
                    "total_topics": 0,
                    "topics": [],
                    "message": "No content in knowledge base"
                }, indent=2)
            }
        
        # Sample chunks for topic extraction
        sample_size = min(20, len(all_data["documents"]))
        sampled_chunks = all_data["documents"][:sample_size]
        combined_text = " ".join(sampled_chunks)
        
        # Truncate for LLM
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
        
        # Parse topics from response
        topics_text = response.content.strip()
        topics_lines = [line.strip() for line in topics_text.split('\n') if line.strip()]
        
        topics = []
        for line in topics_lines:
            clean_topic = line.lstrip('0123456789.-) ').strip()
            if clean_topic:
                topics.append(clean_topic)
        
        return {
            "uri": "kb://topics/extracted",
            "mimeType": "application/json",
            "text": json.dumps({
                "total_topics": len(topics[:10]),
                "topics": topics[:10],
                "source_documents": doc_titles,
                "sample_size": sample_size
            }, indent=2)
        }
        
    except Exception as e:
        return {
            "error": f"Error extracting topics: {str(e)}"
        }
    
#------------ PROMPTS -----------------
#------------ PROMPTS ----------------

@mcp.prompt("teacher/ask-question")
def prompt_ask_question():
    """
    Prompt template for asking educational questions to the teacher.
    Use this to get answers from the knowledge base with teaching expertise.
    """
    return {
        "name": "teacher/ask-question",
        "description": "Ask the teacher a question about topics in your knowledge base",
        "arguments": [
            {
                "name": "question",
                "description": "The question you want to ask",
                "required": True
            },
            {
                "name": "detail_level",
                "description": "Level of detail: brief, detailed, or comprehensive",
                "required": False
            }
        ],
        "template": """You are a knowledgeable and patient teacher. A student has asked you a question.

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
    }


@mcp.prompt("teacher/explain-concept-beginner")
def prompt_explain_beginner():
    """
    Prompt template for beginner-friendly concept explanations.
    Explains concepts in simple terms with analogies.
    """
    return {
        "name": "teacher/explain-concept-beginner",
        "description": "Explain a concept at beginner level (simple terms, no jargon)",
        "arguments": [
            {
                "name": "concept",
                "description": "The concept to explain",
                "required": True
            }
        ],
        "template": """You are an expert teacher explaining a concept to a beginner student.

Knowledge Base Content about "{concept}":
{context}

Concept to Explain: {concept}
Student Level: Beginner

Instructions: Explain in very simple terms suitable for someone with no background. Use everyday analogies and avoid technical jargon. Break down complex ideas step by step.

Teaching Structure:
1. Definition/Overview (in simple language)
2. Key Points (2-3 main ideas, explained simply)
3. Real-world Example or Analogy
4. Why it matters

Base your explanation on the knowledge base content but use your teaching expertise to make it accessible.

Explanation:"""
    }


@mcp.prompt("teacher/explain-concept-intermediate")
def prompt_explain_intermediate():
    """
    Prompt template for intermediate-level concept explanations.
    Standard explanation with technical terms explained.
    """
    return {
        "name": "teacher/explain-concept-intermediate",
        "description": "Explain a concept at intermediate level (standard terminology)",
        "arguments": [
            {
                "name": "concept",
                "description": "The concept to explain",
                "required": True
            }
        ],
        "template": """You are an expert teacher explaining a concept to an intermediate student.

Knowledge Base Content about "{concept}":
{context}

Concept to Explain: {concept}
Student Level: Intermediate

Instructions: Provide a clear explanation using standard terminology. Assume basic familiarity with the subject. Include key technical terms but explain them.

Teaching Structure:
1. Definition with key terminology
2. Key Points (main concepts and relationships)
3. Technical details explained clearly
4. Practical application or example

Base your explanation on the knowledge base content but use your teaching expertise to make it clear and educational.

Explanation:"""
    }


@mcp.prompt("teacher/explain-concept-advanced")
def prompt_explain_advanced():
    """
    Prompt template for advanced-level concept explanations.
    In-depth technical explanation with nuances and implications.
    """
    return {
        "name": "teacher/explain-concept-advanced",
        "description": "Explain a concept at advanced level (technical, in-depth)",
        "arguments": [
            {
                "name": "concept",
                "description": "The concept to explain",
                "required": True
            }
        ],
        "template": """You are an expert teacher explaining a concept to an advanced student.

Knowledge Base Content about "{concept}":
{context}

Concept to Explain: {concept}
Student Level: Advanced

Instructions: Provide an in-depth technical explanation. Use proper terminology, discuss nuances, advanced aspects, and implications. Assume strong background knowledge.

Teaching Structure:
1. Comprehensive definition with technical precision
2. Advanced concepts and theoretical foundations
3. Nuances, edge cases, and limitations
4. Connections to related advanced topics
5. Current research or cutting-edge applications

Base your explanation on the knowledge base content and extend with deep technical insights.

Explanation:"""
    }


@mcp.prompt("teacher/study-plan")
def prompt_study_plan():
    """
    Prompt template for generating personalized study plans.
    Creates day-by-day schedules based on available time.
    """
    return {
        "name": "teacher/study-plan",
        "description": "Generate a personalized study plan for a topic",
        "arguments": [
            {
                "name": "topic",
                "description": "The topic to study",
                "required": True
            },
            {
                "name": "study_time_days",
                "description": "Number of days available (default: 7)",
                "required": False
            }
        ],
        "template": """You are an expert teacher creating a personalized study plan.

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
    }


@mcp.prompt("teacher/summarize-document")
def prompt_summarize():
    """
    Prompt template for document summarization.
    Generates summaries at different length levels.
    """
    return {
        "name": "teacher/summarize-document",
        "description": "Generate a summary of a document from the knowledge base",
        "arguments": [
            {
                "name": "document_name",
                "description": "Name of the document to summarize",
                "required": True
            },
            {
                "name": "length",
                "description": "Summary length: short, medium, or long (default: medium)",
                "required": False
            }
        ],
        "template": """You are a teacher creating a summary of a document for students.

Document title: {document_name}

Document content:
{document_content}

Instructions: {length_instructions}
Focus on the most important information that a student needs to know.

Summary:"""
    }

    #------------ RESOURCE WRAPPER TOOLS (for LangChain client compatibility) ----------------

@mcp.tool("read_documents_list")
def read_documents_list(context: Context = None):
    """
    View all documents in the knowledge base.
    Shows document titles, file paths, chunks, and ingestion dates.
    """
    result = get_documents_list(context)
    return json.loads(result["text"]) if "text" in result else result

@mcp.tool("read_kb_stats")
def read_kb_stats(context: Context = None):
    """
    View knowledge base statistics and information.
    Shows storage size, document count, chunk count, and embedding model details.
    """
    result = get_kb_stats(context)
    return json.loads(result["text"]) if "text" in result else result

@mcp.tool("read_topics")
def read_topics(context: Context = None):
    """
    View auto-extracted topics from all documents in the knowledge base.
    Shows main concepts and subjects covered in your study materials.
    """
    result = get_extracted_topics(context)
    return json.loads(result["text"]) if "text" in result else result

@mcp.tool("read_directories")
def read_directories(context: Context = None):
    """
    View all accessible filesystem directories.
    Shows which directories the server has permission to access.
    """
    result = get_accessible_dirs(context)
    return json.loads(result["text"]) if "text" in result else result


@mcp.tool("get_prompt_ask_question")
def get_prompt_ask_question_tool(context: Context = None):
    """
    Get the prompt template for asking educational questions.
    Returns the template structure with arguments and instructions.
    """
    # Call the underlying function directly
    result = prompt_ask_question()
    return result


@mcp.tool("get_prompt_explain_beginner")
def get_prompt_explain_beginner_tool(context: Context = None):
    """
    Get the prompt template for beginner-level concept explanations.
    Simple terms, analogies, no jargon.
    """
    result = prompt_explain_beginner()
    return result


@mcp.tool("get_prompt_explain_intermediate")
def get_prompt_explain_intermediate_tool(context: Context = None):
    """
    Get the prompt template for intermediate-level concept explanations.
    Standard terminology with explanations.
    """
    result = prompt_explain_intermediate()
    return result


@mcp.tool("get_prompt_explain_advanced")
def get_prompt_explain_advanced_tool(context: Context = None):
    """
    Get the prompt template for advanced-level concept explanations.
    Technical, in-depth, with nuances.
    """
    result = prompt_explain_advanced()
    return result


@mcp.tool("get_prompt_study_plan")
def get_prompt_study_plan_tool(context: Context = None):
    """
    Get the prompt template for generating study plans.
    Day-by-day schedules with learning objectives.
    """
    result = prompt_study_plan()
    return result


@mcp.tool("get_prompt_summarize")
def get_prompt_summarize_tool(context: Context = None):
    """
    Get the prompt template for document summarization.
    Different length options available.
    """
    result = prompt_summarize()
    return result


# Add this at the bottom of your server main.py temporarily
if __name__ == "__main__":
    mcp.run(transport="http",host = "0.0.0.0" , port =8000)

