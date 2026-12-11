# ADR-0017: "n pencerenin k'sı" oylamalı alarm kuralı (ön kayıt)

- Durum: Kabul, **sonuçlardan önce yazıldı** (2026-12-11). Seçim yalnızca eğitim ve doğrulama uçuşlarıyla
  yapılır; test bir kez, yalnızca raporlama için çalıştırılır.
- İlgili: [ADR-0015](0015-event-level-evaluation.md), [ADR-0016](0016-alarm-persistence.md)

## Bağlam

ADR-0016 ile alarm için 6 **ardışık** anomali penceresi istendi. Testte yanlış alarm 8 → 3 oldu, ancak hafif
hasarda (%5) tespit 4,7–4,9 s'ye uzadı. Hafif hasarda sınıflandırıcının kararları aralıklıdır: tek bir normal
pencere ardışık sayacı sıfırlar. "Son n pencerenin en az k'sı anomali" kuralı aralıklı kanıtı biriktirir. Tek
tük yanlış kararlara ise ardışık kural kadar dayanıklı olabilir. Bu varsayım doğrulanmamıştır; ölçülecektir.

**Test seti kullanımı açıkça kayıt altındadır:**
- olay düzeyi ölçülerde test uçuşları ADR-0015'te (eski ayar) ve ADR-0016'da (seçilen ayar) birer kez
  kullanıldı;
- bu çalışma üçüncü kullanımdır;
- hiçbir seçim test sonucuna dayanmaz;
- üç sonuç birlikte raporlanır.

## Karar (protokol, değiştirilmez)

- **Kural:** `EventConfig.vote_window = n` (0 ise eski ardışık kural). Pencereler şöyle sayılır:
  - anomali sınıfı pencere 1, normal ya da `idle` pencere 0 sayılır;
  - `unknown` pencere oylamaya girmez (pencere kaydırılmaz);
  - son n oyda en az `vote_k` tane 1 varsa ANOMALY'ye girilir;
  - çıkış, mevcut kural gibi `exit_count` ardışık normal pencereyle olur.
- **Aday ızgarası:** (k, n) ∈ {(4, 6), (4, 8), (5, 8), (6, 8), (6, 10), (8, 12), (6, 12), (9, 12)};
  `exit_count` = 3. Karşılaştırma için mevcut ardışık (6, 3) de değerlendirilir.
- **Seçim verisi, akışlar ve ölçüler:** ADR-0016 ile aynıdır.
  - Eğitim ve doğrulama uçuşları; sağlam NO_FAULT1–4.
  - Arızalı M1, M2, M3, M5, M6 motorları; eklenmiş başlangıç eğitimde 24, doğrulamada 2 akış.
- **Kısıtlar:**
  1. Eklenmiş başlangıçların tamamı 10 s içinde tespit edilir.
  2. Sağlam uçuşlarda yanlış alarm bölümü sayısı, mevcut (6, 3)'ün seçim verisindeki değerinden fazla
     değildir (0).
  3. Arızalı uçuşlarda 2 s sonrası ANOMALY oranının ortalaması ≥ 0,85.
- **Amaç:** kısıtları sağlayanlar arasında, eklenmiş başlangıçlardaki **en kötü** (en büyük) tespit
  gecikmesi en küçük olan. Gerekçe: test sorunu, en kötü durumda (hafif hasar) ortaya çıktı.
  - Eşitlikte önce ortanca gecikme küçük olan, sonra n'si küçük olan seçilir.
  - Mevcut (6, 3) de yarışır; en iyiyse varsayılan değişmez.
- **Ürün varsayılanı:** seçilen kural test sonucundan bağımsız olarak varsayılan olur.
- **Test bir kez:** `training/alarm_voting.py test`, ADR-0015 protokolüyle yalnızca seçilen aday için çalışır
  ve sonuç dosyası varsa yeniden çalışmayı reddeder. Seçilen aday (6, 3) olursa test çalıştırılmaz (sonucu
  ADR-0016'dadır).
- **Jüri değerlendirmesi değişmez** (`sonuc.json` pencere düzeyindedir).

## Sonuç (2026-12-11): varsayım seçim verisinde desteklenmedi, test çalıştırılmadı

Kaynak: `benchmarks/dogrulama_2026-12-09/alarm_oylama_secim.json` (yalnızca eğitim ve doğrulama).

| Kural | Yanlış alarm | Arızalı ANOMALY oranı | Tespit (26 akış) | Ortanca / en kötü gecikme |
|---|---|---|---|---|
| Ardışık 6 (mevcut) | 0 | 0,934 | 26/26 | 0,795 / 1,904 s |
| Oylama 4/6, 4/8 | 2 | 0,952 / 0,960 | 26/26 | 0,624 / 1,733 s (kısıt dışı) |
| Oylama 5/8 | 1 | 0,951 | 26/26 | 0,709 / 1,819 s (kısıt dışı) |
| Oylama 6/8, 6/10, 6/12 | 0 | 0,937 / 0,950 / 0,957 | 26/26 | 0,795 / 1,904 s |
| Oylama 8/12, 9/12 | 0 | 0,941 / 0,928 | 26/26 | 0,965 / 2,160 s; 1,051 / 2,245 s |

- Daha hızlı tepki veren oylama adayları (k = 4–5) eğitim ve doğrulama sağlam uçuşlarında yanlış alarm üretti;
  kısıt 2'yi geçemedi.
- Kısıtı geçen oylama adayları (6/8, 6/10, 6/12) ortanca ve en kötü gecikmede mevcut ardışık kuralla aynı sonucu
  verdi.
- Eşitlik kuralı mevcut ardışık (6, 3) kuralını seçti. Protokol gereği **test çalıştırılmadı**; varsayılan
  değişmedi.

**Yorum:**
- Testte görülen sorun (hafif hasarda aralıklı kararlar, M4_5) eğitim ve doğrulama uçuşlarında belirgin
  değildir: oradaki arızalı uçuşlarda kararlar zaten süreklidir. Seçim verisi kuralları bu açıdan ayırt edemiyor.
- Oylama kuralının hafif hasarda yardımcı olup olmayacağı ancak aralıklı karar üreten ek (test dışı) veriyle
  sınanabilir; test sonucuna bakarak seçim yapılmayacaktır.
- Oylama kodu kalır ama kapalıdır (`EventConfig.vote_window = 0`); birim testleri vardır.
