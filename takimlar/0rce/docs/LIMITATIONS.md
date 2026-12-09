# Bilinen sınırlamalar

1. **Gerçek O1 doğrulaması yok.** Kart üstü TIDL çalıştırma, C7x gecikmesi, IMU canlı okuma ve demo videosu
   donanım erişimi bekliyor ([BLOCKERS.md](BLOCKERS.md)). Tüm sayılar O1 dışı ortamlardandır.
2. **Darbe sınıfı yarı sentetik.** Gerçek pencerelere modellenmiş şok eklenerek üretildi; ayırt edilmesi kolay
   (F1 ≈ 1,0) ve 3 sınıflı macro F1'i yukarı çeker. Bu yüzden `gercek_veri_macro_f1` ayrıca raporlanır.
3. **Alan farkı (İHA → masa).** Model uçan bir İHA'nın titreşimiyle eğitildi. Masada duran kart eğitim
   dağılımının dışında kalır; bunun için kural tabanlı boşta kapısı eklendi. Masaya yerleştirilmiş bir fanın
   titreşimine verilecek tepki kartta ölçülmeden bilinemez. Gerekirse kart üstü kayıtlarla ince ayar yapılır
   (`tiny_aero record`, `training/finetune_device.py`); bu kayıtlar `test-seti/`'ne konmaz.
4. **Montaj varsayımı.** Dayanıklılık düz montaj (düzlem içi açı serbest, ters olabilir) için sağlandı. Tam 3B
   rastgele yönelimde doğrulama F1 0,743'tür.
5. **Küçük veri.** Uçuş başına yaklaşık 1 dakikalık havada kalma süresi var; doğrulama = 1 hatasız uçuş +
   1 motorun 2 uçuşu, test = 2 hatasız uçuş + 1 motorun 2 uçuşu. Güven aralıkları geniştir.
6. **TIDL INT8 logit doygunluğu.** Uç darbe pencerelerinde (normalize girişte 20–100σ) TIDL çıktısında bir logit
   yaklaşık −3,25'te doyuyor. Bu durum INT16'da ve kırpma ayarı kapatıldığında da sürüyor. Sınıf kararını nadiren
   etkiliyor (test argmax uyumu 0,983, F1 farkı 0,0001).
7. **Sensör okuma.** Sürücü FIFO ya da veri-hazır kesmesi yerine 375 Hz'de yoklama yapar. Saat kayması
   nedeniyle seyrek tekrar veya atlanan örnek olabilir. Okuma ayrı iş parçacığında, sınırlı kuyrukla yapılır.
8. **Sensör zinciri farkı.** Eğitim verisi ArduPilot'un filtrelediği IMU loglarından geliyor; kartta ICM-20948
   DLPF ayarlarıyla benzer bant genişliği hedeflendi ama birebir aynı değildir.
9. **Test seti erişim kaydı.** Bir uyumluluk denemesi sırasında, seçilmemiş E03 modeli test setinde bir kez
   çalıştırıldı ([EXPERIMENTS.md](EXPERIMENTS.md)). Bu sonuç hiçbir kararda kullanılmadı.
10. **Sensör arızaları modelde yok.** Donma, doyma ve zaman boşlukları kural tabanlı doğrulayıcıyla bulunur ve
    model başarımına katılmaz.
11. **Erken uyarı öncü süre sağlamıyor.** Elimizdeki veride gerçek kademeli bozulma yok. Sentetik vekilde
    sınıflandırıcı arızayı %27 karışımda yakalıyor; sağlık indeksi uyarısı alarmdan sonra geliyor. Sağlık
    indeksi şiddet/eğilim göstergesi olarak sunulur.
12. **Açıklamalar sınırlı.** Eksen payları zayıflatma/kaldırma altında tutarlı, ama permütasyon ve gürültü
    testleriyle doğrulanmadı; darbe yönünde model örtmesi zayıf (%40), sinyal kanıtı güçlü (%99).
13. **Bilinmeyen örüntü dedektörü** küçük tek öznitelik kaymalarına (ör. jiroskop sapması, zayıf 30 Hz sinüs)
    duyarsız; eşik eğitim dağılımına göre seçildi ve yeni bir platformda yeniden fit edilmelidir.
14. **Jiro sapması** ilk 10 s boşta dönemindeki değere göre izlenir; kartta kalibrasyon doğrulanmadı.
