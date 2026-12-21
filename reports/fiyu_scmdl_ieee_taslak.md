# Fiyu!: Whistle-Controlled Computer Using SCM-DL (IEEE Taslağı)

Yazarlar: Ece Naz Ünsal ([REDACTED]), Co-Author (Anonymized), Didem Abidin, Muhammet Gökhan Erdem

## I. Introduction
C01-C10 (Volume Up, Volume Down, Play/Pause, Next, Previous, Scroll Up, Scroll Down, Left, Right, Enter/Select) ıslık komutlarıyla bilgisayar kontrolü araştırılmıştır. Amaç, Split-Combine-Merge Deep Learning (SCM-DL) mimarisinin akustik öznitelik seçimiyle birlikte 10 sınıfta ve yeni kullanıcılarda başarımını ölçmektir.

## II. Related Work
Çalışma, referans SCM-DL çerçevesini (IEEE Access, 2025, DOI: 10.1109/ACCESS.2025.3562551) ıslık tabanlı insan-bilgisayar etkileşimine uyarlar.

## III. Materials and Methods
- Veri Denetimi: 1469 ham kayıttan P01 katılımcısına ait 10 adet ftypM4A dosyası bilimsel dürüstlük gereği dışlanmış; 1459 sağlam kayıtla devam edilmiştir.
- Öznitelikler: 16 kHz mono sinyallerden 47 öznitelik; temsili görseller reports/figs/signal_overview_c01_c10.png ve reports/figs/spectrum_grid_c01_c10.png.
- Öznitelik Seçimi: Eğitim kümesine bağlı sızıntısız SelectKBest (ANOVA, MI), Lasso_L1_OVR_RF ve RFE (RFC, ETC, SVC-linear, DTC).
- Modeller ve Protokol: RFC, ETC, SVC, DTC ve 10 sınıflı SCM-DL (checkpoints/scmdl_config.json, seed=42); sızıntısız Mixed-User (1167/292) ve Unseen-User (1081/378, 12 test kişisi, 0 kesişim).
- Gerçek Zamanlı Hat: src/realtime_whistle_control.py (C10 aktivasyon modu, güven eşiği, cooldown, dry-run/execute).

## IV. Experimental Results
- Mixed-User: ETC 0.5370, SCM-DL 0.5281; k=20 ablasyonda en iyi RFE_ETC (0.5133).
- Unseen-User: RFC 0.2150, SCM-DL 0.2310; k=20 ablasyonda en iyi RFE_DTC (0.2239).
- Görseller: reports/figs/model_comparison.png, cm_mixed_user.png, cm_unseen_user.png ve reports/feature_selection_ablation.csv.

## V. Discussion
Mixed-User'da C06 kararlıyken C04-C05 ve C08-C07 karışmakta; Unseen-User'da C04 kırılmakta ve mikrofon/perde kayması genellemeyi düşürmektedir.

## VI. Conclusion
SCM-DL klasik modellerle rekabetçi/üstün genelleme sinyali verse de yeni kullanıcı uyumu için sessizlik kırpma, delta/delta-delta MFCC ve kişi normalizasyonu gereklidir.

## References
[1] D. Abidin and M. G. Erdem, "SCM-DL: Split-Combine-Merge Deep Learning Model Integrated With Feature Selection in Sports for Talent Identification," IEEE Access, vol. 13, pp. 71148-71172, 2025, doi: 10.1109/ACCESS.2025.3562551.

