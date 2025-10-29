# document_processing.py
import os
import time
import pandas as pd
from pathlib import Path
from pdf2image import convert_from_path
import pytesseract
from unstructured.partition.auto import partition
from langchain_community.document_loaders import PyPDFLoader # Keep only needed loaders?
from langchain_core.documents import Document
from typing import List, Tuple

# Import paths from config
from config import DOCS_DIR, IMAGES_DIR, POPPLER_PATH, SUPPORTED_EXTENSIONS, TESSERACT_PATH, OCR_TIMEOUT

# --- Setup Tesseract Path if specified ---
# This might be needed depending on pytesseract setup
# if TESSERACT_PATH and os.path.exists(TESSERACT_PATH):
#     pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# --- Utility Functions ---
def list_supported_files(folder: Path = DOCS_DIR) -> List[Path]:
    """Lists files with supported extensions in the specified folder."""
    print(f"Scanning for supported files in: {folder}")
    found_files = [p for p in Path(folder).glob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    print(f"  > Found {len(found_files)} supported files.")
    return found_files

# --- Parsing Functions ---
def parse_with_unstructured(path: str) -> str:
    """Extract text from docx, txt using unstructured."""
    try:
        elements = partition(filename=path)
        # Combine text elements, handling potential missing text attributes
        text = "\n".join([str(e) for e in elements if hasattr(e, 'text') or isinstance(e, str)])
        return text
    except Exception as e:
        print(f"  ❌ [unstructured] failed for {Path(path).name}: {e}")
        return ""

def parse_excel(path: str) -> str:
    """Extract text from Excel sheets."""
    try:
        xls = pd.ExcelFile(path)
        parts = []
        for sheet in xls.sheet_names:
            # Read sheet trying to interpret all as strings, fill NaN with empty string
            df = pd.read_excel(xls, sheet_name=sheet, dtype=str).fillna("")
            parts.append(f"### Sheet: {sheet}")
            parts.append(" | ".join(df.columns)) # Add header
            for row in df.values:
                parts.append(" | ".join(map(str, row))) # Ensure all are strings
        return "\n".join(parts)
    except Exception as e:
        print(f"  ❌ [excel] failed for {Path(path).name}: {e}")
        return ""

def ocr_pdf_page(image) -> str:
     """Performs OCR on a single image object using pytesseract."""
     try:
          # Explicitly provide Tesseract command if needed (alternative to env var)
          # Use TESSERACT_PATH imported from config
          custom_config = f'--tessdata-dir "{os.path.dirname(TESSERACT_PATH)}/tessdata"' if TESSERACT_PATH else ''
          return pytesseract.image_to_string(image, config=custom_config)
     except Exception as e:
          print(f"   > OCR Error on page: {e}")
          return ""


def extract_images_from_pdf(path: str, output_dir: Path = IMAGES_DIR) -> List[Path]:
    """Extract images from each PDF page and save as PNG."""
    saved_paths = []
    file_stem = Path(path).stem
    print(f"  🖼️ Extracting images from {Path(path).name} to {output_dir}")
    try:
        # Pass poppler_path if specified in config
        poppler_kwargs = {'poppler_path': POPPLER_PATH} if POPPLER_PATH and os.path.exists(POPPLER_PATH) else {}
        pages = convert_from_path(path, dpi=200, **poppler_kwargs)

        for i, page in enumerate(pages, start=1):
            img_filename = f"{file_stem}_page_{i}.png"
            img_path = output_dir / img_filename
            page.save(img_path, "PNG")
            saved_paths.append(img_path)
        print(f"    > Saved {len(saved_paths)} images.")
    except Exception as e:
        print(f"  ❌ [extract_images] error for {Path(path).name}: {e}")
    return saved_paths

# --- Smart PDF Loading ---
def smart_load_pdf(file_path: str, timeout: int = OCR_TIMEOUT) -> Tuple[str, bool]:
    """Safe PDF loading: Try PyPDF, fallback to OCR with timeout."""
    file_name = Path(file_path).name
    print(f"  > Loading PDF: {file_name}...")
    text_content = ""
    ocr_attempted = False
    used_ocr = False

    try:
        # 1. Try PyPDFLoader
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        extracted_text = "\n".join([d.page_content for d in docs if d.page_content])
        if extracted_text.strip():
            print(f"    ✅ Extracted text via PyPDF (digital).")
            text_content = extracted_text
            # No OCR needed or attempted
        else:
            # 2. Fallback to OCR via pdf2image + pytesseract
            print(f"    ⚠️ No text via PyPDF, trying page-by-page OCR (timeout={timeout}s)...")
            ocr_attempted = True
            start_time = time.time()
            text_pages = []
            poppler_kwargs = {'poppler_path': POPPLER_PATH} if POPPLER_PATH and os.path.exists(POPPLER_PATH) else {}

            try:
                 images = convert_from_path(file_path, dpi=150, **poppler_kwargs)
                 print(f"    > Converted {len(images)} pages to images for OCR.")
                 for i, img in enumerate(images):
                      if time.time() - start_time > timeout:
                           print(f"    ⏱️ OCR timed out after page {i}.")
                           break # Stop processing pages
                      print(f"      - OCR on page {i+1}/{len(images)}...")
                      page_text = ocr_pdf_page(img)
                      text_pages.append(page_text)
                 text_content = "\n\n--- Page Separator ---\n\n".join(text_pages)
                 if text_content.strip():
                      print(f"    ✅ OCR successful.")
                      used_ocr = True
                 else:
                      print(f"    ⚠️ OCR completed but extracted no text.")

            except Exception as convert_err:
                 print(f"    ❌ Error during pdf-to-image conversion: {convert_err}")


    except Exception as e:
        print(f"  ❌ Error processing PDF {file_name}: {e}")
        ocr_attempted = True # Mark OCR as likely needed if PyPDF fails badly

    # Return the extracted text and a flag indicating if OCR *successfully* produced text
    return text_content, used_ocr


# --- Main Loading Function ---
def load_all_documents(docs_path: Path = DOCS_DIR, images_output_path: Path = IMAGES_DIR) -> List[Document]:
    """Load all supported documents, handle OCR, extract images."""
    all_doc_objects = []
    print(f"🚀 Starting document loading pipeline from: {docs_path}")

    files_to_process = list_supported_files(docs_path)
    if not files_to_process:
         print("  No supported documents found.")
         return []

    for p in files_to_process:
        p_str = str(p)
        text = ""
        used_ocr = False
        print(f"\n📄 Processing file: {p.name}")

        # Handle based on file type
        try:
            if p.suffix.lower() == ".xlsx":
                text = parse_excel(p_str)
            elif p.suffix.lower() == ".pdf":
                text, used_ocr = smart_load_pdf(p_str)
            elif p.suffix.lower() in [".docx", ".txt"]:
                text = parse_with_unstructured(p_str)
            else:
                print(f"  ⚠️ Skipping unsupported file type: {p.name}")
                continue

            # Create Document for text content
            if text and text.strip():
                # Consistent metadata type 'text'
                meta = {"source": p.name, "path": p_str, "type": "text"}
                all_doc_objects.append(Document(page_content=text, metadata=meta))
                print(f"  > Added text document.")
            else:
                print(f"  ⚠️ No text content extracted from {p.name}")

            # Extract images ONLY if OCR was successfully used on a PDF
            if p.suffix.lower() == ".pdf" and used_ocr:
                img_paths = extract_images_from_pdf(p_str, output_dir=images_output_path)
                for img_path in img_paths:
                    # Content is just a placeholder, path is in metadata
                    img_content = f"[IMAGE_PLACEHOLDER:{img_path.name}]"
                    # Consistent metadata type 'image'
                    img_meta = {"source": p.name, "path": str(img_path), "type": "image"}
                    all_doc_objects.append(Document(page_content=img_content, metadata=img_meta))

        except Exception as proc_err:
            print(f"  ❌❌ Critical error processing {p.name}: {proc_err}")
            # Decide whether to skip the file or halt execution
            continue # Skip this file

    print(f"\n✅ Document loading pipeline finished. Total objects created (text + image placeholders): {len(all_doc_objects)}")
    return all_doc_objects