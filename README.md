# Sistem Loglarında Anomali Tespiti: LSTM ve MLP Karşılaştırması

[DeepLog](https://doi.org/10.1145/3133956.3134015) (Du ve ark., ACM CCS 2017) makalesindeki log anahtarı modelinin PyTorch ile baştan yazılmış hâli. Aynı görev LSTM ve MLP ile çözülüp iki ağ eşit koşullarda karşılaştırılmıştır.

## Nasıl çalışıyor?

Model yalnızca **normal** logları görür ve son 10 olaya bakarak sıradaki olayı tahmin etmeyi öğrenir. Testte gerçek olay modelin ilk `k` tahmininde yoksa o blok **anomali** sayılır.

<p align="center">
  <img src="sonuclar/grafikler/yontem.png" width="480" alt="Yöntemin akışı: pencere, model, en olası k anahtar ve karar">
</p>

## Sonuçlar

HDFS veri seti, 5 farklı seed'in ortalaması:

| Yöntem | Precision | Recall | F1 |
|---|---|---|---|
| **LSTM** | 0.889 | 0.998 | **0.940 ± 0.024** |
| **MLP** | 0.868 | 0.991 | **0.925 ± 0.015** |
| N-gram | 0.907 | 0.784 | 0.841 |
| Basit kural (öğrenme yok) | 0.984 | 0.837 | 0.904 |
| DeepLog (makalede bildirilen) | 0.95 | 0.96 | 0.96 |

- LSTM ile MLP arasındaki fark istatistiksel olarak anlamlı değil (Welch t-testi, p = 0.27).
- MLP'nin eğitimi yaklaşık 8 kat kısa sürüyor (54 sn, LSTM'de 434 sn).
- Anomalilerin %37'si en fazla 10 olaylı bloklar. Bunların nasıl ele alındığı, sonucu ağ türünden daha çok etkiliyor.

Son maddenin etkisi aşağıda görülüyor. *Sade yolda* kısa bloklar değerlendirilemez. *İşaretli yolda* bloğun başına dolgu, sonuna "blok bitti" işareti eklenir ve F1 yaklaşık 0.71'den 0.93 civarına çıkar.

<p align="center">
  <img src="sonuclar/grafikler/f1_k.png" width="480" alt="Sade ve işaretli yolda k değerine göre F1 skoru">
</p>

`k`, öğrenme hızı ve batch boyutu test verisine bakılmadan, doğrulama bloklarıyla seçilmiştir.

## Kurulum

Python 3.13 ile denenmiştir.

```bash
git clone https://github.com/ERSING10/deeplog-anomali-tespiti.git
cd deeplog-anomali-tespiti
pip install torch numpy matplotlib
```

## Demo

Eğitilmiş modeller depoda hazır, eğitim yapmadan çalışır:

```bash
python src/demo.py
```

Farklı blokların logları karışık sırada gelir, beklenmeyen olayda alarm verilir:

```text
[ ok  ] blok_03  olay 23
[ALARM] blok_02  olay 20    beklenenler: 21, 23, son, 4, 26
```

Başka bloklar için `--seed 5`, MLP için `--model MLP` eklenebilir.

## Deneyleri baştan çalıştırma

Sırayla çalıştırılır. Sonuçlar `sonuclar/` klasöründeki dosyaların üzerine yazılır.

| Adım | Komut | Ne yapar? |
|---|---|---|
| 1 | `python src/ayar_deneme.py` | Öğrenme hızını ve batch boyutunu seçer |
| 2 | `python src/deneyler.py` | İki ağı farklı pencere boyutlarıyla eğitir, `k` değerini seçer |
| 3 | `python src/tam_egitim.py` | Modelleri bütün normal bloklarla eğitir |
| 4 | `python src/analiz.py` | Basit yöntemlerle karşılaştırır, anomalileri gruplar |
| 5 | `python src/grafikler.py` ve `python src/semalar.py` | Grafikleri ve şemaları çizer |

İlk iki adım uzun sürer: toplam 104 eğitim yapılır, aynı anda 7 tanesi yürür.

## Klasörler

```text
src/
  veri.py              logları okur, pencerelere böler
  modeller.py          LSTM ve MLP
  egitim.py            eğitim döngüsü, erken durdurma
  degerlendirme.py     alarm kararı, k seçimi, F1
  basit_yontemler.py   N-gram ve basit kural
  test_verisi.py       test bloklarını gruplar
  ...                  yukarıdaki adımlar ve demo
veri/                  HDFS log dizileri
sonuclar/              deney sonuçları, modeller, grafikler
```

## Veri ve kaynaklar

- Log dizileri [wuyifan18/DeepLog](https://github.com/wuyifan18/DeepLog) deposundan alınmıştır, lisansı `veri/` klasöründedir. Modeller ve deney kodu bu depodan bağımsız yazılmıştır.
- M. Du, F. Li, G. Zheng, V. Srikumar, "DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning," ACM CCS, 2017.
- W. Xu ve ark., "Detecting Large-Scale System Problems by Mining Console Logs," ACM SOSP, 2009.
