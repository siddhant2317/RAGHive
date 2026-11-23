from __future__ import annotations

import io
import logging
import os
import tempfile
from typing import Any, Optional

from app.config import get_settings
from app.services.llm import describe_chart_image, vlm_available

logger = logging.getLogger(__name__)


def is_docling_available() -> bool:
    """Check if IBM Docling and required components are installed and importable."""
    try:
        import docling
        from docling.document_converter import DocumentConverter
        return True
    except Exception:
        return False


def _pil_to_png_bytes(image: Any) -> bytes:
    """Convert a PIL Image or similar image object to PNG bytes."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _extract_image_from_picture(pic: Any, doc: Any) -> Optional[Any]:
    """Safely obtain PIL Image from a Docling PictureItem across docling versions."""
    if hasattr(pic, "get_image"):
        try:
            img = pic.get_image(doc)
            if img is not None:
                return img
        except Exception as exc:
            logger.debug("pic.get_image(doc) failed: %s", exc)
    if hasattr(pic, "image") and pic.image is not None:
        return pic.image
    return None


def _extract_caption_from_picture(pic: Any, doc: Any) -> Optional[str]:
    """Safely extract caption string from a Docling PictureItem."""
    if hasattr(pic, "caption") and pic.caption:
        try:
            if hasattr(pic.caption, "text"):
                val = pic.caption.text(doc) if callable(pic.caption.text) else pic.caption.text
                if val:
                    return str(val).strip()
            return str(pic.caption).strip()
        except Exception:
            return None
    return None


def _extract_page_no(item: Any) -> int:
    """Safely extract 1-based page number from element provenance."""
    if hasattr(item, "prov") and item.prov:
        prov = item.prov
        if isinstance(prov, list) and len(prov) > 0:
            first = prov[0]
            if hasattr(first, "page_no"):
                return int(first.page_no)
        elif hasattr(prov, "page_no"):
            return int(prov.page_no)
    return 1


def _build_converter():
    """Configure IBM Docling DocumentConverter with TableFormer and figure extraction."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    settings = get_settings()
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_table_structure = True

    # Disable OCR by default to avoid RapidOCR ONNX 'bad allocation' errors on CPU.
    # Digital PDFs already have native text streams; TableFormer and Layout analysis still run.
    pipeline_options.do_ocr = getattr(settings, "docling_do_ocr", False)

    try:
        if settings.docling_table_mode == "fast":
            pipeline_options.table_structure_options.mode = TableFormerMode.FAST
        else:
            pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
    except Exception as exc:
        logger.debug("Notice while setting TableFormer mode: %s", exc)

    if settings.docling_extract_charts:
        pipeline_options.generate_picture_images = True
        try:
            pipeline_options.images_scale = 1.0
        except Exception:
            pass

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def parse_pdf_docling(pdf_bytes: bytes, filename: str) -> dict[str, Any]:
    """Parse a PDF document using IBM Docling and optional VLM chart-to-table analysis.

    Returns a dictionary containing:
      - pages: dict mapping page_no -> markdown text (with tables & charts embedded)
      - tables_count: total tables detected and extracted by TableFormer
      - charts_count: total charts/diagrams analyzed and converted by VLM
      - full_markdown: raw exported markdown from Docling
    """
    settings = get_settings()
    temp_file = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    temp_path = temp_file.name

    try:
        temp_file.write(pdf_bytes)
        temp_file.close()

        logger.info("[docling] Beginning layout & TableFormer parsing for %s...", filename)
        converter = _build_converter()
        conv_res = converter.convert(temp_path)
        doc = conv_res.document

        tables_count = 0
        if hasattr(doc, "tables") and doc.tables:
            tables_count = len(doc.tables)

        # -----------------------------------------------------------------------
        # VLM Chart Extraction: Crop pictures & convert to Markdown tables
        # -----------------------------------------------------------------------
        charts_by_page: dict[int, list[str]] = {}
        charts_count = 0

        can_run_vlm = settings.docling_extract_charts and vlm_available()
        pictures = getattr(doc, "pictures", []) or []

        if pictures and can_run_vlm:
            logger.info("[docling] Found %d picture/chart elements in %s. Running VLM analysis...", len(pictures), filename)
            for idx, pic in enumerate(pictures, start=1):
                if not vlm_available():
                    logger.info("[docling] VLM offline or model not found. Skipping remaining %d pictures.", len(pictures) - idx + 1)
                    break
                try:
                    pil_img = _extract_image_from_picture(pic, doc)
                    if pil_img is None:
                        continue

                    page_no = _extract_page_no(pic)
                    caption = _extract_caption_from_picture(pic, doc)
                    png_bytes = _pil_to_png_bytes(pil_img)

                    # Query VLM to convert chart image to Markdown table
                    chart_markdown = describe_chart_image(png_bytes, caption=caption, page_no=page_no)
                    if chart_markdown:
                        header = f"\n\n### [Figure / Chart: Page {page_no} - {caption or f'Graphic #{idx}'}]\n"
                        full_chart_block = f"{header}{chart_markdown}\n"
                        charts_by_page.setdefault(page_no, []).append(full_chart_block)
                        charts_count += 1
                        logger.info("[docling] Converted chart %d (page %d) into structured table.", idx, page_no)
                except Exception as exc:
                    logger.warning("[docling] Failed to process picture #%d with VLM: %s", idx, exc)
        elif pictures:
            logger.info("[docling] Found %d pictures, but VLM extraction is offline or disabled.", len(pictures))

        # -----------------------------------------------------------------------
        # Page-wise Assembly: Map text, TableFormer tables, and charts to pages
        # -----------------------------------------------------------------------
        pages_content: dict[int, list[str]] = {}

        # Strategy A: Iterate items in reading order if available
        item_iteration_succeeded = False
        if hasattr(doc, "iterate_items"):
            try:
                for item, _level in doc.iterate_items():
                    p_no = _extract_page_no(item)
                    item_type = type(item).__name__

                    if "Table" in item_type and hasattr(item, "export_to_markdown"):
                        try:
                            tbl_md = item.export_to_markdown(doc) if callable(item.export_to_markdown) else str(item)
                            pages_content.setdefault(p_no, []).append(f"\n\n{tbl_md}\n\n")
                            continue
                        except Exception:
                            pass

                    if hasattr(item, "text") and item.text:
                        text_val = str(item.text).strip()
                        if text_val:
                            pages_content.setdefault(p_no, []).append(text_val)

                item_iteration_succeeded = bool(pages_content)
            except Exception as exc:
                logger.debug("[docling] iterate_items failed (%s). Falling back to export_to_markdown.", exc)

        # Strategy B: Fallback to whole-document markdown export
        full_md = ""
        if hasattr(doc, "export_to_markdown"):
            try:
                full_md = doc.export_to_markdown()
            except Exception as exc:
                logger.warning("[docling] export_to_markdown error: %s", exc)

        if not item_iteration_succeeded:
            # If item iteration didn't yield page buckets, place full document at page 1
            pages_content = {1: [full_md or "(document content)"]}

        # Append VLM-extracted charts to their respective pages
        for p_no, chart_blocks in charts_by_page.items():
            for block in chart_blocks:
                pages_content.setdefault(p_no, []).append(block)

        # Join content per page
        final_pages: dict[int, str] = {
            p_no: "\n\n".join(parts) for p_no, parts in pages_content.items() if parts
        }

        return {
            "pages": final_pages,
            "tables_count": tables_count,
            "charts_count": charts_count,
            "full_markdown": full_md,
        }

    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def ingest_pdf_with_docling(data: bytes, filename: str, doc_id: Optional[str] = None) -> tuple[int, int, int]:
    """Ingest a PDF using IBM Docling + VLM, feeding into Small-to-Big chunking.

    Returns:
        tuple of (chunk_count, tables_count, charts_count)
    """
    from app.services.ingest import chunk_text
    from app.services.vectorstore import upsert_chunks

    parsed = parse_pdf_docling(data, filename)
    pages = parsed.get("pages") or {}
    tables_count = int(parsed.get("tables_count") or 0)
    charts_count = int(parsed.get("charts_count") or 0)

    chunks: list[dict[str, Any]] = []
    for page_no, page_text in sorted(pages.items()):
        if not page_text or not page_text.strip():
            continue
        page_chunks = chunk_text(page_text, source=filename, page=page_no)
        chunks.extend(page_chunks)

    if not chunks and parsed.get("full_markdown"):
        # Fallback if page text was empty but full_markdown has text
        chunks = chunk_text(parsed["full_markdown"], source=filename, page=1)

    upserted = upsert_chunks(chunks, doc_id=doc_id)
    return upserted, tables_count, charts_count
