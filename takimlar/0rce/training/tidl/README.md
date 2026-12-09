# TIDL derleme (AM67A / J722S, SDK 11.00)

Amaç: TinyMotionNet ONNX modelini x86_64 bir Docker host'unda TIDL için derlemek
(C7x/MMA artifact'leri), hangi katmanların C7x'e, hangilerinin CPU'ya düştüğünü
görmek ve TIDL host emülasyonu (INT8) ile ONNX Runtime CPU (FP32) çıktısını karşılaştırmak.

## Sürümler (sabitlenmiş)

| Bileşen | Değer |
|---|---|
| edgeai-tidl-tools | tag `11_00_06_00` (forum /t/984 önerisi), `advanced_options:c7x_firmware_version=11_00_00_00` |
| Base image | `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb`, Python 3.10.12 |
| `onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl` | sha256 `d96e1f8823cecf58444924103d98697d8d7df96007b604eb613f437e2d3b64ab` |
| `TIDL_TOOLS/AM67A/tidl_tools.tar.gz` | sha256 `24506b955d2059ebf6890d3b8be507dc0f3e427d2f54a99ead6eab762386e318` (version.txt: `SOC=am67a`, `a20dedb0e7fb135488cefe346f51c1da7d793147`; `model/manifest.json` → `extra.tidl.tools`). `11_00_08_00` alternatifi (`8d07b623…`) yalnızca ön denemelerde kullanıldı |
| pip | numpy 1.23.0, onnx 1.14.0, protobuf 3.20.3 |

Minimal kurulum yeterli: torch/requirements_pc.txt, C7000 CGT, osrt_deps, ARM GCC **gerekmedi**.
İmaj ~684 MB.

## Dosyalar

- `Dockerfile` – TI dosyalarını sha256 doğrulamasıyla indirir.
- `compile_tidl.py` – `--onnx --out-dir --calib-npy [N,6,1,128] --frames --tensor-bits [--deny-op Gemm] [--opt k=v]`;
  `artifacts/` + `compile_report.json` (subgraph sayısı, delege edilen/edilmeyen düğümler, sürümler, süreler, artifact boyut/sha256).
- `emulate_compare.py` – TIDL emülasyonu vs CPU: max/mean abs fark, argmax uyumu → `emulate_report.json`.
- `run_on_host.sh` – geliştirici makinesinden tek komut: dosyaları host'a kopyalar, imaj yoksa build eder,
  derler + emüle eder, sonuçları geri kopyalar. Container: `--rm --cpus=4 --memory=6g --shm-size=1g --network=none`.

## Çalıştırma

```bash
# final derleme (docs/REPRODUCIBILITY.md §4): --deny-op yok, 64 kalibrasyon karesi
TIDL_HOST=<ssh-alias> \
  training/tidl/run_on_host.sh model/tinymotionnet.onnx <calib.npy> <cikti_dizini> 64 8 <val_emul_258.npy>
# yedek seçenek: COMPILE_ARGS="--deny-op Gemm" (Gemm CPU'da); yer tutucu için calib/test yerine random:64
```

`run_on_host.sh` emülasyon girdisini konteynere `<ad>_test.npy` adıyla kopyalar. Bu yüzden
`model/manifest.json` → `extra.tidl.host_emulation_vs_cpu.inputs` alanında `final_full_test.npy` görünür; içerik
`val_emul_258.npy`, yani 258 **doğrulama** penceresidir, test seti değildir.

Board'a kopyalanacak olan: `<out>/artifacts/` içindeki `allowedNode.txt`, `onnxrtMetaData.txt`,
`subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin` (+ `model.onnx`). `tempDir/` sadece debug içindir.

## Final derleme (`tmn-w-375hz-dcyf-v1`)

1 alt-graf, 11/11 düğüm C7x'te (Gemm dahil, `--deny-op` yok), INT8, eğitim kümesinden 64 kalibrasyon karesi,
`11_00_06_00` + `c7x_firmware_version=11_00_00_00`. 258 doğrulama penceresinde x86 emülasyonu ↔ CPU FP32 argmax
uyumu 0,992 (maks. logit farkı 2,05). Gemm'i CPU'da bırakmak argmax uyumunu değiştirmedi (0,992), bu yüzden tek
alt-graf korundu ([`docs/EXPERIMENTS.md`](../../docs/EXPERIMENTS.md)). Bölümleme x86 derleyici raporundandır;
**kartta doğrulanmadı.**

## Ön bulgular (eğitilmemiş yer tutucu modeller, rastgele kalibrasyon, 11_00_08_00; tarihsel)

- Her iki varyant da derlendi: **1 subgraph, tüm düğümler C7x'te** (std 11/11, nopool 9/9).
  MaxPool kernel (1,2) stride (1,2) TIDL tarafından kabul edildi ve FP32 (tensor_bits=32) emülasyonu
  CPU ile birebir aynı (max fark 7e-8) → grafik semantiği doğru.
- ReLU, Conv'a gömülüyor; Flatten yok ediliyor; Gemm → `TIDL_InnerProductLayer`.
- `subgraph_0_tidl_net.bin` ≈ 1.34 MB, `subgraph_0_tidl_io_1.bin` 189 KB.
- **Sorun 1:** `add_data_convert_ops=0` iken x86 emülasyonu ReLU/Flatten çıkışlarını yanlış döndürdü.
  TI örneklerindeki gibi `3` yapılınca düzeldi → script varsayılanı 3.
- **Sorun 2 (önemli):** son katman (Gemm) bias'ı INT8 ve INT16'da kırpılıyor gibi davranıyor
  (sabit, sınıfa göre sapma; logit aralığının %18–44'ü). Bias sıfırlanınca veya Gemm CPU'da
  bırakılınca (`--deny-op Gemm`) fark aralığın %0.3–0.4'üne iniyor. Ağırlık ölçeği büyüyünce sapma azalıyor
  (bias'ın akümülatör ölçeğinde doyması ile uyumlu; kök neden **doğrulanmadı**).
  O zamanki öneri: eğitilmiş modelde tekrar ölç; fark sürerse `--deny-op Gemm`. Eğitilmiş final modelde fark
  argmax kararını değiştirmedi; Gemm C7x'te bırakıldı (yukarıda).
- argmax uyumu 1.0 ama eğitilmemiş model tüm girdilerde aynı sınıfı veriyor → zayıf kanıt.
- Emülasyon süreleri C7x gecikmesini **göstermez**; kartta ölçülmeli.
- Docker'da TIDL yazılabilir bir çalışma dizini (mkstemp) ve yeterli `/dev/shm` ister (`-w /work/out`, `--shm-size=1g`).
