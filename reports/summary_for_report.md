# SCM-DL Islık Kontrollü Bilgisayar — Rapor Özeti

- **Veri Seti:** 1469 ham kayıt; 10 adet `ftypM4A` (`200316053`, C01–C10) dışlandı, **1459 sağlam kayıt** kullanıldı.
- **Bölmeler:** Mixed-User (1167 train / 292 test) ve Unseen-User (1081 train / 378 test, 12 test kişisi, kişi kesişimi 0).
- **Öznitelikler:** 47 akustik öznitelik (`features.csv`, 0 hata, 0 NaN/inf).
- **Karşılaştırma:**
  - Mixed-User: En iyi baseline ETC (k=43) `macro_f1 = 0.5370`, SCM-DL `accuracy = 0.5377`, `macro_f1 = 0.5281`.
  - Unseen-User: En iyi baseline RFC (k=20) `macro_f1 = 0.2150`, SCM-DL `accuracy = 0.2407`, `macro_f1 = 0.2310`.
- **Hata Analizi:** Mixed-User'da C06 en güçlü (27 doğru), C04–C05 ve C08–C07 karışıyor. Unseen-User'da C04 sıfır doğru tahminle kırılıyor; C01–C02–C06 ve C03–C07–C08–C09–C10 kümeleri oluşuyor.
