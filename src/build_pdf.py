import re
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

REPORT_DIR = Path("reports")
FIG_DIR = REPORT_DIR / "figs"
DATA_DIR = Path("data/processed")
OUT_PDF = REPORT_DIR / "fiyu_scmdl_rapor_renkli.pdf"


def register_tr_fonts() -> tuple[str, str]:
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
    reg_name, bold_name = "Helvetica", "Helvetica-Bold"
    for p in font_candidates:
        if p.exists():
            pdfmetrics.registerFont(TTFont("TRFont", str(p)))
            reg_name = "TRFont"
            break
    for p in bold_candidates:
        if p.exists():
            pdfmetrics.registerFont(TTFont("TRFontBold", str(p)))
            bold_name = "TRFontBold"
            break
    return reg_name, bold_name


def normalize_pid(pid: str) -> str:
    return re.split(r"[_-]+", str(pid).strip())[0]


def top_confusions_text(cm_path: Path, limit: int = 3) -> str:
    df = pd.read_csv(cm_path, index_col=0)
    pairs = []
    for true_cls in df.index:
        for pred_cls in df.columns:
            if true_cls != pred_cls:
                cnt = int(df.loc[true_cls, pred_cls])
                if cnt > 0:
                    pairs.append((cnt, str(true_cls), str(pred_cls)))
    pairs.sort(reverse=True)
    if not pairs:
        return "karışan sınıf çifti yok"
    return ", ".join(f"{t} → {p} ({c})" for c, t, p in pairs[:limit])


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    font_name, bold_name = register_tr_fonts()

    # Load actual pipeline outputs dynamically (no hardcoded stale numbers)
    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    clean = pd.read_csv(DATA_DIR / "manifest_clean.csv")
    feat_df = pd.read_csv(DATA_DIR / "features.csv")
    split_m = pd.read_csv(DATA_DIR / "split_mixed.csv")
    split_u = pd.read_csv(DATA_DIR / "split_unseen.csv")
    scmdl_df = pd.read_csv(REPORT_DIR / "scmdl_results.csv")
    bl_m_df = pd.read_csv(REPORT_DIR / "baselines_mixed_user.csv")
    bl_u_df = pd.read_csv(REPORT_DIR / "baselines_unseen_user.csv")
    sgkf_path = REPORT_DIR / "baselines_sgkf5_unseen.csv"
    fs_path = REPORT_DIR / "feature_selection_ablation.csv"

    meta_cols = {"file_path", "participant_id", "command_norm", "folder_class"}
    n_features = sum(1 for c in feat_df.columns if c not in meta_cols)
    n_raw = len(manifest)
    n_clean = len(clean)
    n_corrupt = int((manifest["status"] != "ok").sum())
    n_users = clean["participant_id"].astype(str).map(normalize_pid).nunique()

    m_tr = int((split_m["split_mixed"] == "train").sum())
    m_te = int((split_m["split_mixed"] == "test").sum())
    u_tr = int((split_u["split_unseen"] == "train").sum())
    u_te = int((split_u["split_unseen"] == "test").sum())
    u_pids = split_u["participant_id"].astype(str).map(normalize_pid)
    u_tr_users = set(u_pids[split_u["split_unseen"] == "train"])
    u_te_users = set(u_pids[split_u["split_unseen"] == "test"])
    u_overlap = len(u_tr_users & u_te_users)

    bl_m = bl_m_df.sort_values("macro_f1", ascending=False).iloc[0]
    bl_u = bl_u_df.sort_values("macro_f1", ascending=False).iloc[0]
    sc_m = scmdl_df[scmdl_df["experiment"] == "Mixed_User"].sort_values("macro_f1", ascending=False).iloc[0]
    sc_u = scmdl_df[scmdl_df["experiment"] == "Unseen_User"].sort_values("macro_f1", ascending=False).iloc[0]

    doc = SimpleDocTemplate(
        str(OUT_PDF), pagesize=A4,
        leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleTR", parent=styles["Heading1"], fontName=bold_name, fontSize=16.5,
        leading=21, textColor=colors.HexColor("#0f172a"), spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SubTR", parent=styles["Normal"], fontName=font_name, fontSize=9.6,
        textColor=colors.HexColor("#334155"), spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "H2TR", parent=styles["Heading2"], fontName=bold_name, fontSize=12,
        leading=15.5, textColor=colors.HexColor("#1d4ed8"), spaceBefore=11, spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyTR", parent=styles["Normal"], fontName=font_name, fontSize=9.3,
        leading=13.5, textColor=colors.HexColor("#1e293b"), spaceAfter=6,
    )

    story = []
    full_w = A4[0] - 3.2 * cm
    banner = Table(
        [[Paragraph("SCM-DL Islık Kontrollü Bilgisayar — Güncel Teknik Rapor", title_style)]],
        colWidths=[full_w],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
        ("LINEBEFORE", (0, 0), (0, -1), 5, colors.HexColor("#2563eb")),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(banner)
    story.append(Spacer(1, 6))
    # Replace '& Ekip Arkadaşı' with the partner's full name before submission
    story.append(Paragraph(
        "Teslim Hedefi: 06.01.2027 [23:00]  |  Ekip: 2 Kişilik Grup (Ece Naz Ünsal - 244101059 & Ekip Arkadaşı)",
        subtitle_style,
    ))

    kpi_data = [
        ["Sağlam Kayıt", "Unseen Bölmesi", "Akustik Öznitelik", "En İyi Mixed F1", "En İyi Unseen F1"],
        [
            f"{n_clean} / {n_raw}\n({n_corrupt} bozuk hariç)",
            f"{u_tr} / {u_te}\n({len(u_te_users)} test, kesişim: {u_overlap})",
            f"{n_features} Sayısal\n(+4 meta sütun)",
            f"{float(bl_m['macro_f1']):.4f} ({bl_m['model']})\nSCM-DL: {float(sc_m['macro_f1']):.4f}",
            f"{float(bl_u['macro_f1']):.4f} ({bl_u['model']})\nSCM-DL: {float(sc_u['macro_f1']):.4f}",
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[full_w / 5] * 5)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f8fafc")),
        ("FONTNAME", (0, 0), (-1, 0), bold_name),
        ("FONTNAME", (0, 1), (-1, 1), font_name),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi_tbl)

    story.append(Paragraph("1. Veri Seti Denetimi ve Bölmeler", h2_style))
    story.append(Paragraph(
        f"Ham veri setindeki {n_raw} ses kaydından {n_corrupt} bozuk dosya kapsam dışında bırakılmış ve "
        f"{n_users} tekil katılımcıya ait {n_clean} sağlam kayıt (16 kHz mono, 400 Hz yüksek geçiren filtre, "
        f"sessizlik kırpma ve {n_features} sayısal akustik öznitelik) ile çalışılmıştır. "
        f"Mixed-User bölmesi {m_tr} eğitim / {m_te} test, Unseen-User bölmesi ise "
        f"{u_tr} eğitim ({len(u_tr_users)} kişi) / {u_te} test ({len(u_te_users)} kişi, kesişim: {u_overlap}) şeklindedir.",
        body_style,
    ))

    story.append(Paragraph("2. Baseline ve SCM-DL Karşılaştırması", h2_style))
    comp_rows = [
        ["Deney", "Model / Ayar", "Accuracy", "Macro F1", "Not"],
        ["Mixed-User", f"{bl_m['model']} ({bl_m['selector']}, k={int(bl_m['k'])})", f"{float(bl_m['accuracy']):.4f}", f"{float(bl_m['macro_f1']):.4f}", "En iyi klasik baseline"],
        ["Mixed-User", f"SCM-DL ({sc_m['selector']}, k={int(sc_m['k'])})", f"{float(sc_m['accuracy']):.4f}", f"{float(sc_m['macro_f1']):.4f}", "En iyi SCM-DL"],
        ["Unseen-User", f"{bl_u['model']} ({bl_u['selector']}, k={int(bl_u['k'])})", f"{float(bl_u['accuracy']):.4f}", f"{float(bl_u['macro_f1']):.4f}", "En iyi klasik baseline"],
        ["Unseen-User", f"SCM-DL ({sc_u['selector']}, k={int(sc_u['k'])})", f"{float(sc_u['accuracy']):.4f}", f"{float(sc_u['macro_f1']):.4f}", "En iyi SCM-DL"],
    ]
    if sgkf_path.exists():
        sgkf_best = pd.read_csv(sgkf_path).sort_values("macro_f1_mean", ascending=False).iloc[0]
        comp_rows.append([
            "SGKF (5 kat)",
            f"{sgkf_best['model']} ({sgkf_best['selector']}, k={int(sgkf_best['k'])})",
            f"{float(sgkf_best['accuracy_mean']):.4f}",
            f"{float(sgkf_best['macro_f1_mean']):.4f}",
            f"Std: +/- {float(sgkf_best['macro_f1_std']):.4f}",
        ])
    comp_tbl = Table(comp_rows, colWidths=[2.8 * cm, 4.9 * cm, 2.2 * cm, 2.2 * cm, 5.7 * cm])
    comp_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), bold_name),
        ("FONTNAME", (0, 1), (-1, -1), font_name),
        ("FONTSIZE", (0, 0), (-1, -1), 8.3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdfa")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#99f6e4")),
        ("ALIGN", (2, 1), (3, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(comp_tbl)
    story.append(Spacer(1, 8))

    cmp_img = FIG_DIR / "model_comparison.png"
    if cmp_img.exists():
        story.append(Image(str(cmp_img), width=15.0 * cm, height=9.0 * cm))

    if fs_path.exists():
        fs_df = pd.read_csv(fs_path)
        fs_u = fs_df[fs_df["experiment"] == "Unseen_User"].sort_values("macro_f1", ascending=False).iloc[0]
        story.append(Paragraph("3. Öznitelik Seçimi Ablasyonu", h2_style))
        story.append(Paragraph(
            f"Toplam {len(fs_df)} ablasyon koşusunda Unseen-User tarafında en yüksek RFC prob skoru "
            f"{fs_u['method']} (k={int(fs_u['k'])}) ile Macro-F1 {float(fs_u['macro_f1']):.4f} olarak ölçülmüştür. "
            "Detaylı sıralama ve seçim sıklıkları reports/feature_selection_summary.md dosyasındadır.",
            body_style,
        ))

    story.append(Paragraph("4. Karışıklık Matrisi ve Hata Özeti", h2_style))
    cm_notes = []
    for tag, label in (("mixed_user", "Mixed-User"), ("unseen_user", "Unseen-User")):
        matches = sorted(REPORT_DIR.glob(f"scmdl_cm_{tag}_*.csv"))
        if matches:
            cm_notes.append(f"{label} en sık karışan çiftler: {top_confusions_text(matches[-1])}")
    if cm_notes:
        story.append(Paragraph(" | ".join(cm_notes) + ".", body_style))

    img_row = []
    for tag in ("mixed_user", "unseen_user"):
        p = FIG_DIR / f"cm_{tag}.png"
        if p.exists():
            img_row.append(Image(str(p), width=8.6 * cm, height=6.8 * cm))
    if len(img_row) == 2:
        imgs_tbl = Table([img_row], colWidths=[8.9 * cm, 8.9 * cm])
        imgs_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(imgs_tbl)

    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1")))
    story.append(Paragraph(
        "Kaynak: D. Abidin ve M. G. Erdem, IEEE Access, cilt 13, s. 71148-71172, 2025 "
        "(DOI: 10.1109/ACCESS.2025.3562551).",
        body_style,
    ))
    doc.build(story)
    print(f"PDF generated: {OUT_PDF}")


if __name__ == "__main__":
    main()
