# ADR-0021 sonuçları: motorlar arası genelleme müdahaleleri (LOMO, tek tohum)

`genelleme_lomo.json`: üç önceden kayıtlı aday (A: uçuş başına AdaBN, B: uçuş düzeyi artırım, C: mixup), ADR-0020
ile aynı beş LOMO katı, son dönem, tohum 1. Test uçuşları ve `test-seti/` kullanılmadı. Karar: üçü de olumsuz;
jüri modeli değişmedi. Ayrıntı ve tablo: [`docs/adr/0021-generalisation-lomo.md`](../../docs/adr/0021-generalisation-lomo.md).
Üretim: `python -m training.generalisation_lomo train --cand B,C` ve `... evaluate --cand A,B,C`
(eğitimlerin bir kısmı Apollon sunucusunda, Docker içinde; ADR'deki uygulama notlarına bakın).
