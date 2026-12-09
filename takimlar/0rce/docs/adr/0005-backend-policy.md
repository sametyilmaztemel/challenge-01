# ADR-0005: Çıkarım backend politikası

**Karar.**
* `--backend tidl`: `TIDLExecutionProvider` yoksa, artefaktlar yoksa ya da oturum TIDL'yi etkinleştirmezse
  `BackendUnavailable` ile durur.
* `--backend cpu`: geliştirme/referans.
* `--backend auto`: TIDL denenir; CPU'ya yalnızca `--allow-cpu-fallback` verilmişse geçilir. Geçiş nedeni
  stderr'e, `sonuc_meta.json`'a ve `ek_metrikler.tidl_aktif` (1/0) alanına yazılır.

`degerlendir.sh` varsayılan olarak `auto + --allow-cpu-fallback` kullanır: jüri kartında TIDL'nin çalışması beklenir; artefakt
uyumsuzluğu gibi beklenmeyen bir durumda değerlendirme çökmez ama sonuç açıkça "CPU" olarak işaretlenir.
`TINY_AERO_BACKEND=tidl` ile yalnızca-TIDL çalıştırma zorlanabilir.

**Gerekçe.** Sessiz CPU geri dönüşü hızlandırıcı kullanımı hakkında yanıltıcı izlenim yaratır; tamamen katı
politika ise tek bir artefakt sorununda değerlendirmeyi `calistirma_hatasi` ile sıfırlar.
