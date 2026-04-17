"""
PDF Service - Tạo phiếu đăng ký khám bệnh dạng PDF.
Sử dụng ReportLab để generate PDF chuyên nghiệp.
"""
import os
import io
from datetime import datetime
from pathlib import Path

from reportlab.lib.pagesizes import A5
from reportlab.lib.units import mm, cm
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from app.config import BASE_DIR

# ===================== FONT SETUP =====================
# Thử đăng ký font hỗ trợ tiếng Việt
_FONT_NAME = "Helvetica"  # Fallback
_FONT_BOLD = "Helvetica-Bold"

def _try_register_vietnamese_font():
    """Thử đăng ký font hỗ trợ tiếng Việt (Ưu tiên Arial trên Windows)."""
    global _FONT_NAME, _FONT_BOLD
    
    # 1. Thử Arial (Hỗ trợ tiếng Việt tốt nhất trên Windows)
    try:
        win_font = "C:/Windows/Fonts/arial.ttf"
        win_font_bold = "C:/Windows/Fonts/arialbd.ttf"
        if os.path.exists(win_font):
            pdfmetrics.registerFont(TTFont("ArialUnicode", win_font))
            _FONT_NAME = "ArialUnicode"
        if os.path.exists(win_font_bold):
            pdfmetrics.registerFont(TTFont("ArialUnicode-Bold", win_font_bold))
            _FONT_BOLD = "ArialUnicode-Bold"
        
        # Nếu đã tìm thấy font Arial thì return luôn
        if _FONT_NAME == "ArialUnicode":
            return
    except Exception:
        pass

    # 2. Fallback sang DejaVuSans nếu không có Arial
    try:
        import reportlab
        font_dir = Path(reportlab.__file__).parent / "fonts"
        dejavu_path = font_dir / "DejaVuSans.ttf"
        dejavu_bold_path = font_dir / "DejaVuSans-Bold.ttf"
        
        if dejavu_path.exists():
            pdfmetrics.registerFont(TTFont("DejaVuSans", str(dejavu_path)))
            _FONT_NAME = "DejaVuSans"
        if dejavu_bold_path.exists():
            pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(dejavu_bold_path)))
            _FONT_BOLD = "DejaVuSans-Bold"
    except Exception:
        pass

_try_register_vietnamese_font()


# ===================== PDF OUTPUT DIR =====================
PDF_OUTPUT_DIR = BASE_DIR / "data" / "pdf_slips"
PDF_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ===================== COLORS =====================
PRIMARY_COLOR = HexColor("#1565C0")      # Xanh dương đậm
SECONDARY_COLOR = HexColor("#E3F2FD")    # Xanh nhạt
ACCENT_COLOR = HexColor("#FF6F00")       # Cam
TEXT_COLOR = HexColor("#212121")
LIGHT_GRAY = HexColor("#F5F5F5")
BORDER_COLOR = HexColor("#BBDEFB")


def generate_registration_slip_pdf(registration_data: dict) -> str:
    """
    Tạo phiếu đăng ký khám bệnh PDF.

    Args:
        registration_data: Dict chứa thông tin đăng ký (từ registration_service)

    Returns:
        Đường dẫn tuyệt đối tới file PDF đã tạo.
    """
    patient_id = registration_data.get("patient_id", 0)
    queue_number = registration_data.get("queue_number", "N/A")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"phieu_kham_{patient_id}_{timestamp}.pdf"
    filepath = PDF_OUTPUT_DIR / filename

    # Tạo PDF với khổ A5 (nhỏ gọn, phù hợp phiếu khám)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        str(filepath),
        pagesize=A5,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
    )

    elements = []

    # ── HEADER ──
    header_style = ParagraphStyle(
        "Header", fontName=_FONT_BOLD, fontSize=14,
        textColor=PRIMARY_COLOR, alignment=TA_CENTER, spaceAfter=2 * mm,
    )
    sub_header_style = ParagraphStyle(
        "SubHeader", fontName=_FONT_NAME, fontSize=9,
        textColor=TEXT_COLOR, alignment=TA_CENTER, spaceAfter=4 * mm,
    )

    elements.append(Paragraph("TRUNG TAM Y TE TP CAO LANH", header_style))
    elements.append(Paragraph("Tinh Dong Thap", sub_header_style))

    # Đường kẻ
    elements.append(HRFlowable(
        width="100%", thickness=2, color=PRIMARY_COLOR,
        spaceAfter=4 * mm, spaceBefore=2 * mm,
    ))

    # ── TITLE ──
    title_style = ParagraphStyle(
        "Title", fontName=_FONT_BOLD, fontSize=16,
        textColor=ACCENT_COLOR, alignment=TA_CENTER,
        spaceAfter=6 * mm, spaceBefore=2 * mm,
    )
    elements.append(Paragraph("PHIEU DANG KY KHAM BENH", title_style))

    # ── QUEUE NUMBER (nổi bật) ──
    queue_style = ParagraphStyle(
        "Queue", fontName=_FONT_BOLD, fontSize=28,
        textColor=PRIMARY_COLOR, alignment=TA_CENTER, spaceAfter=2 * mm,
    )
    queue_label_style = ParagraphStyle(
        "QueueLabel", fontName=_FONT_NAME, fontSize=10,
        textColor=TEXT_COLOR, alignment=TA_CENTER, spaceAfter=6 * mm,
    )
    elements.append(Paragraph(f"{queue_number}", queue_style))
    elements.append(Paragraph("So thu tu", queue_label_style))

    elements.append(HRFlowable(
        width="100%", thickness=1, color=BORDER_COLOR,
        spaceAfter=4 * mm,
    ))

    # ── PATIENT INFO TABLE ──
    label_style = ParagraphStyle(
        "Label", fontName=_FONT_BOLD, fontSize=10,
        textColor=TEXT_COLOR,
    )
    value_style = ParagraphStyle(
        "Value", fontName=_FONT_NAME, fontSize=10,
        textColor=TEXT_COLOR,
    )

    info_data = [
        [Paragraph("Ho ten:", label_style),
         Paragraph(registration_data.get("full_name", "N/A"), value_style)],
        [Paragraph("Nam sinh:", label_style),
         Paragraph(registration_data.get("date_of_birth", "N/A"), value_style)],
        [Paragraph("Trieu chung:", label_style),
         Paragraph(registration_data.get("symptoms", "N/A"), value_style)],
        [Paragraph("Khoa kham:", label_style),
         Paragraph(registration_data.get("department", "N/A"), value_style)],
        [Paragraph("So nguoi cho:", label_style),
         Paragraph(str(registration_data.get("waiting_count", 0)), value_style)],
        [Paragraph("Thoi gian:", label_style),
         Paragraph(registration_data.get("registration_time", "N/A"), value_style)],
    ]

    col_widths = [35 * mm, 75 * mm]
    info_table = Table(info_data, colWidths=col_widths)
    info_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (0, -1), 0),
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GRAY),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [LIGHT_GRAY, HexColor("#FFFFFF")]),
        ("LINEBELOW", (0, 0), (-1, -2), 0.5, BORDER_COLOR),
    ]))
    elements.append(info_table)

    elements.append(Spacer(1, 6 * mm))
    elements.append(HRFlowable(
        width="100%", thickness=1, color=BORDER_COLOR,
        spaceAfter=4 * mm,
    ))

    # ── FOOTER ──
    footer_style = ParagraphStyle(
        "Footer", fontName=_FONT_NAME, fontSize=8,
        textColor=TEXT_COLOR, alignment=TA_CENTER, spaceAfter=2 * mm,
    )
    elements.append(Paragraph(
        "Vui long mang phieu nay den khoa kham va cho goi so thu tu.",
        footer_style
    ))
    elements.append(Paragraph(
        "Chuc anh/chi suc khoe!",
        footer_style
    ))

    # Build PDF
    doc.build(elements)

    return str(filepath)


def generate_slip_bytes(registration_data: dict) -> bytes:
    """
    Tạo PDF dưới dạng bytes (để trả về qua API response).
    """
    filepath = generate_registration_slip_pdf(registration_data)
    with open(filepath, "rb") as f:
        return f.read()
