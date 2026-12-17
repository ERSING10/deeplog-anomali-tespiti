# Log dizilerini okur ve pencerelere böler.
import json
import random
from pathlib import Path

import torch

PROJE = Path(__file__).resolve().parent.parent
VERI_KLASORU = PROJE / "veri"
SONUC_KLASORU = PROJE / "sonuclar"

# Gerçek olaylar 1..28 arasındadır. 0 ve 29'u biz ekledik.
DOLGU = 0           # "burada henüz olay yok"
BLOK_BITTI = 29     # "blok burada bitti"
SINIF_SAYISI = 30

H = 10      # ana deneylerdeki pencere boyutu (makaledeki değer)


def json_oku(dosya_adi):
    with open(SONUC_KLASORU / dosya_adi, encoding="utf-8") as dosya:
        return json.load(dosya)


def json_yaz(dosya_adi, veri):
    with open(SONUC_KLASORU / dosya_adi, "w", encoding="utf-8") as dosya:
        json.dump(veri, dosya, ensure_ascii=False, indent=1)


# Dosyadaki her satır bir bloktur: "5 5 22" -> (5, 5, 22)
def dizileri_oku(dosya_adi):
    diziler = []
    with open(VERI_KLASORU / dosya_adi, encoding="utf-8") as dosya:
        for satir in dosya:
            olaylar = [int(olay) for olay in satir.split()]
            if olaylar:
                diziler.append(tuple(olaylar))
    return diziler


# Normal blokları karıştırır; %80'i eğitime, %20'si doğrulamaya gider.
def egitim_dogrulama_ayir(diziler):
    karisik = list(diziler)
    random.Random(42).shuffle(karisik)
    dogrulama_sayisi = int(len(karisik) * 0.2)
    dogrulama = karisik[:dogrulama_sayisi]
    egitim = karisik[dogrulama_sayisi:]
    return egitim, dogrulama


# İşaretli yol: başa h tane dolgu, sona "blok bitti" işareti ekler.
def isaretle(dizi, h):
    return (DOLGU,) * h + dizi + (BLOK_BITTI,)


# Bir bloğu (önceki h olay, sıradaki olay) çiftlerine böler.
# İşaretli yol dışında, h veya daha az olaylı bloktan pencere çıkmaz.
def pencerele(dizi, h, isaretli):
    if isaretli:
        dizi = isaretle(dizi, h)
    pencereler = []
    for i in range(len(dizi) - h):
        onceki_olaylar = dizi[i:i + h]
        siradaki_olay = dizi[i + h]
        pencereler.append((onceki_olaylar, siradaki_olay))
    return pencereler


# Bütün blokların pencerelerini tek tabloda toplar: X girdiler, y doğru cevaplar.
def pencere_tablosu(diziler, h, isaretli):
    X, y = [], []
    for dizi in diziler:
        for onceki_olaylar, siradaki_olay in pencerele(dizi, h, isaretli):
            X.append(onceki_olaylar)
            y.append(siradaki_olay)
    return torch.tensor(X), torch.tensor(y)


def pencereleri_yazdir(pencereler):
    for onceki_olaylar, siradaki_olay in pencereler:
        print("  ", *onceki_olaylar, " ->", siradaki_olay)


# Veriyi tanıtan kısa bir özet basar.
def main():
    normal_bloklar = dizileri_oku("hdfs_train")
    test_normal = dizileri_oku("hdfs_test_normal")
    test_anomali = dizileri_oku("hdfs_test_abnormal")
    egitim, dogrulama = egitim_dogrulama_ayir(normal_bloklar)

    print("Blok sayıları")
    print("  Eğitim      :", len(egitim))
    print("  Doğrulama   :", len(dogrulama))
    print("  Test normal :", len(test_normal))
    print("  Test anomali:", len(test_anomali))

    print("\nÖrnek blok:", *egitim[0])
    print(f"İlk 3 penceresi (h={H}):")
    pencereleri_yazdir(pencerele(egitim[0], h=H, isaretli=False)[:3])

    kisa_blok = min(test_anomali, key=len)
    print("\nKısa anomali bloğu:", *kisa_blok)
    sade_pencereler = pencerele(kisa_blok, h=H, isaretli=False)
    print("Sade yolda pencere sayısı:", len(sade_pencereler))
    print("İşaretli yolda pencereleri:")
    pencereleri_yazdir(pencerele(kisa_blok, h=H, isaretli=True))


if __name__ == "__main__":
    main()
