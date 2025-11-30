# backend/document_processing.py
import os
import time
from pathlib import Path
from unstructured.partition.auto import partition
from langchain_core.documents import Document
from typing import List

# Import paths from config
from config import DOCS_DIR, IMAGES_DIR, SUPPORTED_EXTENSIONS

# --- Utility Functions ---
def list_supported_files(folder: Path = DOCS_DIR) -> List[Path]:
    """Lists files with supported extensions in the specified folder."""
    print(f"Scanning for supported files in: {folder}")
    found_files = [p for p in Path(folder).glob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    print(f"  > Found {len(found_files)} supported files.")
    return found_files

# --- Main Loading Function ---
def load_all_documents(docs_path: Path = DOCS_DIR, images_output_path: Path = IMAGES_DIR, file_list: List[Path] = None) -> List[Document]:
    """
    Load all supported documents using 'unstructured'.
    This will extract text, tables, and embedded images.
    """
    all_doc_objects = []
    
    # Decide whether to scan folder or use provided list
    if file_list is None:
        print(f" Starting full document scan in: {docs_path}")
        files_to_process = list_supported_files(docs_path)
    else:
        print(f" Starting incremental load for {len(file_list)} new file(s)...")
        files_to_process = file_list

    if not files_to_process:
         print("  No documents to process.")
         return []
         
    # Ensure the image output directory exists
    images_output_path.mkdir(parents=True, exist_ok=True)

    for p in files_to_process:
        p_str = str(p)
        print(f"\n Processing file: {p.name}")

        try:
            # Use unstructured.partition to extract all elements
            # strategy="hi_res" is CRITICAL for extracting images from mixed PDFs
            elements = partition(
                filename=p_str,
                # --- Image Extraction Settings ---
                extract_images_in_pdf=True,
                extract_image_output_dir=str(images_output_path),
                # --- Table Settings ---
                infer_table_structure=True,
                # --- Performance ---
                strategy="hi_res", # <--- CRITICAL: Forces vision model to look for images even in digital PDFs
            )

            # Process the extracted elements
            for elem in elements:
                # 1. Handle Text and Table elements
                # We check for various text types to capture everything
                if "Text" in str(type(elem)) or "Title" in str(type(elem)) or \
                   "Table" in str(type(elem)) or "NarrativeText" in str(type(elem)) or \
                   "ListItem" in str(type(elem)):
                    
                    content = str(elem)
                    
                    # For tables, add HTML representation if available (helps LLM understand grid)
                    if "Table" in str(type(elem)):
                        table_html = getattr(elem.metadata, "text_as_html", "")
                        if table_html:
                            content = f"Table Content:\n{content}\n\nTable (HTML format):\n{table_html}"
                    
                    if content.strip():
                        meta = {
                            "source": p.name, 
                            "path": p_str, 
                            "type": "text", 
                            "page_number": getattr(elem.metadata, "page_number", 1)
                        }
                        all_doc_objects.append(Document(page_content=content, metadata=meta))

                # 2. Handle Image elements
                elif "Image" in str(type(elem)):
                    img_path = getattr(elem.metadata, "image_path", None)
                    
                    # Sometimes path is not absolute, check output dir
                    if img_path:
                        # Ensure we store the full path
                        if not os.path.isabs(img_path):
                             img_path = str(images_output_path / Path(img_path).name)

                        if os.path.exists(img_path):
                            print(f"  > Found extracted image: {Path(img_path).name}")
                            img_content = f"[IMAGE_PLACEHOLDER:{Path(img_path).name}]"
                            img_meta = {
                                "source": p.name, 
                                "path": img_path, 
                                "type": "image",
                                "page_number": getattr(elem.metadata, "page_number", 1)
                            }
                            all_doc_objects.append(Document(page_content=img_content, metadata=img_meta))

            print(f"  > Finished processing {p.name}")

        except Exception as proc_err:
            print(f"   Critical error processing {p.name} with unstructured: {proc_err}")
            continue # Skip this file

    print(f"\n Document loading pipeline finished. Total objects created (text + image placeholders): {len(all_doc_objects)}")
    return all_doc_objects