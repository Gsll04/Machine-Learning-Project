# Fiyu! Whistle-Controlled Computer Using SCM-DL

CSE3220 bitirme projesi kapsamında C01-C10 ıslık komutlarının Split-Combine-Merge Deep Learning (SCM-DL) ve klasik modellerle sınıflandırılması.

- Ekip: 2 kişilik grup (Ece Naz Ünsal - [REDACTED] ve Co-Author (Anonymized))
- Teslim Tarihi: 06.01.2027 [23:00]
- Referans: D. Abidin ve M. G. Erdem, IEEE Access, cilt 13, s. 71148-71172, 2025 (DOI: 10.1109/ACCESS.2025.3562551)

## Veri Seti ve Bilimsel Dürüstlük
- Ham kayıt: 1469 (data/raw/ altında 1-10 klasörleri; repoya dahil edilmez).
- Hariç tutulan: 10 kayıt (P01, ftypM4A kapsayıcı hatası).
- Kullanılan sağlam kayıt: 1459 (47 akustik öznitelik, sızıntısız Mixed-User ve Unseen-User bölmeleri).

## Temel Bulgular
- Mixed-User: En iyi baseline ETC macro_f1 = 0.5370, SCM-DL macro_f1 = 0.5281.
- Unseen-User: En iyi baseline RFC macro_f1 = 0.2150, SCM-DL macro_f1 = 0.2310.
- Öznitelik Seçimi Ablasyonu (k=20): reports/feature_selection_ablation.csv (Lasso + RFE-RFC/ETC/SVC/DTC).
- Gerçek Zamanlı Kontrol Prototipi: src/realtime_whistle_control.py (aktivasyon modu, güven eşiği, cooldown, varsayılan dry-run).

## Çalıştırma Sırası
1. .venv\Scripts\Activate.ps1
2. python .\src\signal_analysis.py
3. python .\src\feature_selection_ablation.py
4. python .\src\save_scmdl_config.py
5. python .\src\realtime_whistle_control.py
6. python .\src\plot_reports.py
7. python .\src\build_pdf.py

## Teslimde Eklenmesi Gereken Manuel Kalemler
- 6-8 sayfalık IEEE PDF/LaTeX nihai dizgisi (reports/fiyu_scmdl_rapor_renkli.pdf özet/ek rapor olarak korunur).
- Tüm üyelerin yüzlerinin göründüğü, kod anlatımlı ve canlı demolü proje videosu.


## Reproducibility & Dataset Access
- `data/` is excluded via `.gitignore`; obtain the raw whistle dataset per course/instructor instructions and place it under `data/` before running `src/features.py`.
- Saved artifacts under `checkpoints/`: `scmdl_best_sel_k20.pt`, `scaler_sel_k20.joblib`, `label_encoder.joblib`, `selected_features_k20.json`.
- Live demo (default dry-run, keyboard activation, 1.2s cooldown): `python src/realtime_demo_mic.py --duration 1.5 --cooldown 1.2`.
