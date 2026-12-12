# AI4BE Ödev 1

[English](README.md) · **Türkçe**

Ridge doğrusal regresyon, M5 Prime ve Random Forest ile BIM simülasyon verilerinden enerji kullanım yoğunluğunu (EUI) ve işletme enerjisini (OE) tahmin eder. [Proje mimarisi](docs/ARCHITECTURE.tr.md)

## Kur ve kontrol et

Python 3.12 gerekir. Kurulum komutu `.venv-ai4be/` ortamını oluşturur, `requirements.txt` içindeki sürümleri kurar ve içe aktarmaları kontrol eder.

```bash
bash scripts/setup.sh
source .venv-ai4be/bin/activate
python -m unittest discover -s tests -v
python part1.py --quick
```

Kısa koşunun çıktıları `runs/smoke/` dizinine gider. Daha dar bir kontrol için `--part 1 --target EUI --model LR --output runs/smoke-eui-lr` ekle. Farklı bir Python 3.12 çalıştırılabilir dosyasını seçmek için `PYTHON_BIN=/yol/python3.12 bash scripts/setup.sh` kullan.

## Deneyleri çalıştır

- **COA, EP ve BSOA** algoritmalarının grubuna atandığını doğrula. Proje bu üç algoritmayı GA ve PSO ile birlikte kullanıyor. Bölüm 1, Optuna’yı da karşılaştırıyor.
- OE dönemini doğrula. Kaynak çalışma kitabı OE birimini kBtu, ödev ise kBtu/yıl olarak veriyor. `raw` kaynak değerini korur. Değerlerin bina ömrü boyunca toplam olduğu doğrulanırsa `annualized` seç. Kod, toplamı kayıtlı bina ömrüne böler.

```bash
python part1.py --part all --iterations 1000 --oe-unit raw
```

Tam koşu `runs/grouped/` dizinini kullanır. Yarım kalan koşuya devam etmek için aynı komuta `--resume` ekle. Deney kodu, girdiler, paket sürümleri ve deney ayarları aynı kalmalı. Yeni koşu için `--output runs/<kosu-adi>` kullan. `rerun_oe_ga_only.py` komutu Bölüm 2 ile aynı akışı kullanır ve varsayılan olarak `runs/oe-ga/` dizinine yazar.

## Teslim dosyalarını üret

Yerel `config/submission-members.csv` dosyasını kullan. Gerekirse `config/submission-members.example.csv` dosyasını kopyalayıp grup üyelerinin numaralarını ve adlarını doldur. Üye bilgisi Git dışında kalır.

```bash
python generate_report_figures.py
python build_submission.py
```

Grafik komutu PNG ve SVG dosyalarını seçilen koşunun dizinine yazar. Teslim komutu 1.000 iterasyonluk tek bir tam koşudan Word raporunu ve öğrenci numaralı ZIP’i `submission/` altında üretir.

## Klasör düzeni

| Konum | İçerik |
| --- | --- |
| `ai4be/` | Veri, model, optimizasyon, deney ve raporlama kodu |
| `data/source/` | EUI ve OE ARFF dosyaları ve kaynak çalışma kitabı |
| `docs/` | Mimari ve yerel ödev PDF’si |
| `tests/` | Regresyon kontrolleri |
| `runs/`, `archive/legacy/` | Gruplu koşular ve önceki satır bazlı çıktılar |

İlk kurulum yerel ödev deposu içindir. Uzak depo ve yayın işlemleri ayrı yürütülür.
