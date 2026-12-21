from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Windows'ta Türkçe karakter destekli font bul
font_candidates = [
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/DejaVuSans.ttf"),
    Path("C:/Windows/Fonts/calibri.ttf"),
]
bold_candidates = [
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/DejaVuSans-Bold.ttf"),
    Path("C:/Windows/Fonts/calibrib.ttf"),
]

font_name = "Helvetica"
bold_name = "Helvetica-Bold"
for p in font_candidates:
    if p.exists():
        pdfmetrics.registerFont(TTFont("TRFont", str(p)))
        font_name = "TRFont"
        break
for p in bold_candidates:
    if p.exists():
        pdfmetrics.registerFont(TTFont("TRFontBold", str(p)))
        bold_name = "TRFontBold"
        break

out_pdf = Path("reports/fiyu_scmdl_rapor_renkli.pdf")
doc = SimpleDocTemplate(
    str(out_pdf),
    pagesize=A4,
    leftMargin=1.6 * cm,
    rightMargin=1.6 * cm,
    topMargin=1.6 * cm,
    bottomMargin=1.6 * cm,
)

styles = getSampleStyleSheet()
title_style = ParagraphStyle(
    "TitleTR",
    parent=styles["Heading1"],
    fontName=bold_name,
    fontSize=17,
    leading=22,
    textColor=colors.HexColor("#0f172a"),
    spaceAfter=4,
)
subtitle_style = ParagraphStyle(
    "SubTR",
    parent=styles["Normal"],
    fontName=font_name,
    fontSize=10,
    textColor=colors.HexColor("#334155"),
    spaceAfter=10,
)
h2_style = ParagraphStyle(
    "H2TR",
    parent=styles["Heading2"],
    fontName=bold_name,
    fontSize=12.5,
    leading=16,
    textColor=colors.HexColor("#1d4ed8"),
    spaceBefore=12,
    spaceAfter=6,
)
body_style = ParagraphStyle(
    "BodyTR",
    parent=styles["Normal"],
    fontName=font_name,
    fontSize=9.8,
    leading=14,
    textColor=colors.HexColor("#1e293b"),
    spaceAfter=6,
)

story = []

# Başlık bandı
banner = Table(
    [[Paragraph("SCM-DL Islık Kontrollü Bilgisayar — Teknik Değerlendirme Raporu", title_style)]],
    colWidths=[A4[0] - 3.2 * cm],
)
banner.setStyle(
    TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
        ("LINEBEFORE", (0, 0), (0, -1), 5, colors.HexColor("#2563eb")),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
    ])
)
story.append(banner)
story.append(Spacer(1, 6))
story.append(Paragraph("Teslim Hedefi: 06.01.2027 [23:00]  |  Ekip: 2 Kişilik Grup (Ece Naz Ünsal - 244101059 & Ekip Arkadaşı)", subtitle_style))

# Özet kutuları
kpi_data = [
    ["Sağlam Kayıt", "Bölmeler", "Öznitelik", "En İyi Mixed F1", "En İyi Unseen F1"],
    ["1459 / 1469\n(10 M4A hariç)", "Mixed & Unseen\n(Kesişim: 0)", "47 Akustik\n(0 NaN/inf)", "0.5370 (ETC)\nSCM-DL: 0.5281", "0.2310 (SCM-DL)\nRFC: 0.2150"],
]
kpi_tbl = Table(kpi_data, colWidths=[(A4[0] - 3.2 * cm) / 5] * 5)
kpi_tbl.setStyle(
    TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f8fafc")),
        ("FONTNAME", (0, 0), (-1, 0), bold_name),
        ("FONTNAME", (0, 1), (-1, 1), font_name),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ])
)
story.append(kpi_tbl)

# 1. Veri Seti ve Bilimsel Dürüstlük
story.append(Paragraph("1. Veri Seti Denetimi ve Bilimsel Dürüstlük", h2_style))
story.append(
    Paragraph(
        "Ham veri setindeki 1469 ses kaydından 10 adedi (200316053 katılımcısına ait C01-C10 dosyaları), "
        "uzantısı .wav olmasına rağmen M4A kapsayıcısında (ftypM4A) bulunduğu için ses kütüphanesiyle açılamamış "
        "ve şeffaflık notuyla eğitim/test kapsamı dışında bırakılmıştır. Kalan 1459 sağlam kayıt üzerinde "
        "sızıntısız Mixed-User (1167 eğitim / 292 test) ve Unseen-User (1081 eğitim / 378 test, 12 test kişisi, "
        "kişi kesişimi 0) ayrımları oluşturulmuştur.",
        body_style,
    )
)

# 2. Model Karşılaştırması
story.append(Paragraph("2. Baseline ve SCM-DL Karşılaştırması", h2_style))
comp_rows = [
    ["Deney", "Model / Ayar", "Accuracy", "Macro F1", "Not"],
    ["Mixed-User", "ETC (k=43, ANOVA/MI)", "0.5445", "0.5370", "En güçlü klasik baseline"],
    ["Mixed-User", "SCM-DL (PyTorch)", "0.5377", "0.5281", "Baseline ile başa baş"],
    ["Unseen-User", "RFC (k=20, ANOVA)", "0.2407", "0.2150", "Yeni kişide belirgin düşüş"],
    ["Unseen-User", "SCM-DL (PyTorch)", "0.2407", "0.2310", "En iyi Unseen macro F1"],
]
comp_tbl = Table(comp_rows, colWidths=[3.0 * cm, 4.7 * cm, 2.3 * cm, 2.3 * cm, 5.5 * cm])
comp_tbl.setStyle(
    TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), bold_name),
        ("FONTNAME", (0, 1), (-1, -1), font_name),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdfa")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#99f6e4")),
        ("ALIGN", (2, 1), (3, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ])
)
story.append(comp_tbl)
story.append(Spacer(1, 8))

cmp_img = Path("reports/figs/model_comparison.png")
if cmp_img.exists():
    story.append(Image(str(cmp_img), width=15.5 * cm, height=8.8 * cm))

# 3. Hata Analizi
story.append(Paragraph("3. Karışıklık Matrisi ve Hata Analizi", h2_style))
story.append(
    Paragraph(
        "Mixed-User senaryosunda C06 sınıfı 27 doğru tahminle en yüksek ayrılabilirliği gösterirken C04-C05 ve "
        "C08-C07 çiftlerinde karışmalar görülmektedir. Unseen-User senaryosunda ise C04 sınıfı 0 doğru tahminle "
        "kırılmakta; C01-C02-C06 ve C03-C07-C08-C09-C10 olmak üzere iki komşu küme ortaya çıkmaktadır. Bu tablo, "
        "47 özet özniteliğin yeni kullanıcıdaki mikrofon/perde kaymasını tam yakalayamadığını göstermektedir.",
        body_style,
    )
)

img_row = []
for tag in ["mixed_user", "unseen_user"]:
    p = Path(f"reports/figs/cm_{tag}.png")
    if p.exists():
        img_row.append(Image(str(p), width=8.6 * cm, height=6.7 * cm))
if len(img_row) == 2:
    imgs_tbl = Table([img_row], colWidths=[8.9 * cm, 8.9 * cm])
    imgs_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    story.append(imgs_tbl)

story.append(Spacer(1, 8))
story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1")))
story.append(
    Paragraph(
        "Sonraki İyileştirme Önerisi: Sessizlik kırpma (trim) ve delta/delta-delta MFCC dinamiklerinin eklenmesi, "
        "özellikle Unseen-User C04 kırılmasının azaltılması için öncelikli adaydır.",
        body_style,
    )
)

doc.build(story)
print(f"PDF olusturuldu: {out_pdf}")
