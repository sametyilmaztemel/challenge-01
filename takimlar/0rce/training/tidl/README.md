# TIDL derleme (AM67A / J722S, SDK 11.00)

Amaç: TinyMotionNet ONNX modelini x86_64 bir Docker host'unda TIDL için derlemek
(C7x/MMA artifact'leri), hangi katmanların C7x'e, hangilerinin CPU'ya düştüğünü
görmek ve TIDL host emülasyonu (INT8) ile ONNX Runtime CPU (FP32) çıktısını karşılaştırmak.

## Sürümler (sabitlenmiş)

| Bileşen | Değer |
|---|---|
| edgeai-tidl-tools | tag `11_00_08_00` (= `rel_11_00`), C7x firmware `11_00_00_00` (varsayılan, kartta firmware değişikliği gerekmez) |
| Base image | `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb`, Python 3.10.12 |
| `onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl` | sha256 `d96e1f8823cecf58444924103d98697d8d7df96007b604eb613f437e2d3b64ab` |
| `TIDL_TOOLS/AM67A/tidl_tools.tar.gz` | sha256 `8d07b62367f0955c223660a6a17ce38b7c1f23b3f4536dea1fb2266609b9ce7d` (version.txt: `SOC=j722s`, `COMMIT_ID=bc197239a0903317cbb6c26341d1a59286f09f20`) |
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
TIDL_HOST=<ssh-alias> COMPILE_ARGS="--deny-op Gemm" \
  training/tidl/run_on_host.sh model.onnx calib.npy /tmp/tidl_out/std 32 8 test.npy
# yer tutucu için: calib.npy yerine random:64, test.npy yerine random:64
```

Board'a kopyalanacak olan: `<out>/artifacts/` içindeki `allowedNode.txt`, `onnxrtMetaData.txt`,
`subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin` (+ `model.onnx`). `tempDir/` sadece debug içindir.

## Bulgular (eğitilmemiş yer tutucu modeller, rastgele kalibrasyon)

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
  Öneri: eğitilmiş modelde tekrar ölç; fark sürerse `--deny-op Gemm` (64x4 MAC, CPU'da ihmal edilebilir).
- argmax uyumu 1.0 ama eğitilmemiş model tüm girdilerde aynı sınıfı veriyor → zayıf kanıt.
- Emülasyon süreleri C7x gecikmesini **göstermez**; kartta ölçülmeli.
- Docker'da TIDL yazılabilir bir çalışma dizini (mkstemp) ve yeterli `/dev/shm` ister (`-w /work/out`, `--shm-size=1g`).
