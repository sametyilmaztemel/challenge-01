# ADR-0007: Montaja göre kısıtlı dayanıklılık şartı (ADR-0006'yı değiştirir)

**Tarih:** 2026-12-09. Bu karar, aşağıdaki yeni adayların (E08yf, E08yfw) **hiçbir sonucu görülmeden** yazıldı.

**Bağlam.** ADR-0006 uygunluk şartı olarak tam 3B rastgele rotasyonda ve 180° ters montajda macro F1 ≥ 0,90
istedi. Tohum-1 sonuçları (yalnızca doğrulama): E05dc (ivme DC çıkarımı) temiz 0,989 / ters 0,623 /
rastgele 0,691; E07dc (DC + tam SO(3) artırımı) temiz 0,830 / ters 0,826 / rastgele 0,852. Tam SO(3)
değişmezliği, gerçek kullanımda karşılaşılmayan yönelimler için (kart dik, eğik) model kapasitesini harcıyor.

**Karar.** Gerçek kullanım koşulu "kart düz monte edilir; düzlem içi açısı (yaw) serbest, ters de takılabilir"
olarak tanımlanır. Uygunluk şartı: `yaw_flip_macro_f1 ≥ 0,90` ve `flip180x_macro_f1 ≥ 0,90` (3 tohum
ortalaması). Tam SO(3) skoru (`rot_random_macro_f1`) seçim şartı değildir ama her aday için raporlanır.
Seçim kuralının geri kalanı (en yüksek ortalama doğrulama F1; < 0,005 farkta az MAC; test seti bir kez) aynıdır.
Yeni adaylar: E08yf (DC çıkarımı + yaw/ters artırımı) ve E08yfw (aynısı, 24-48-96 genişlik).

**Sonuç.** Demo düzeneği bu varsayıma uymalıdır: kart masaya düz konur (`docs/DEMO_GUIDE.md`).

**Uygulama notu.** Kural E08yfw'yi seçti (tohum 2 paketlendi). Test seti, model dondurulduktan sonra aynı modelle
iki backend'de (CPU FP32, x86 TIDL INT8 emülasyonu) çalıştırıldı; seçilmemiş E03 modeliyle önceki tek erişim
[`docs/EXPERIMENTS.md`](../EXPERIMENTS.md) erişim kaydındadır.
