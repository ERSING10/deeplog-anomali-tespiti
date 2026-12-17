# Karışık gelen logları tek tek okur, anomaliyi anında bildirir.
# Çalıştırma: py src/demo.py
import argparse
import random
import time

import torch

from modeller import modeli_yukle
from veri import BLOK_BITTI, DOLGU, H, dizileri_oku


# Her bloğun son 10 olayını tutar, gelen olayı ilk k tahminle karşılaştırır.
class AnomaliIzleyici:
    def __init__(self, model, k):
        self.model = model.eval()
        self.k = k
        self.son_olaylar = {}

    @torch.no_grad()
    def olay_geldi(self, blok, olay):
        if blok not in self.son_olaylar:
            self.son_olaylar[blok] = [DOLGU] * H
        pencere = self.son_olaylar[blok]

        puanlar = self.model(torch.tensor([pencere]))[0]
        beklenenler = puanlar.topk(self.k).indices.tolist()
        alarm = olay not in beklenenler

        self.son_olaylar[blok] = pencere[1:] + [olay]
        return alarm, beklenenler


# Testten rastgele normal ve anomalili bloklar seçip karıştırır.
def bloklari_sec(rastgele, normal_sayisi, anomali_sayisi):
    secilenler = []
    for dizi in rastgele.sample(dizileri_oku("hdfs_test_normal"), normal_sayisi):
        secilenler.append((dizi, "normal"))
    for dizi in rastgele.sample(dizileri_oku("hdfs_test_abnormal"), anomali_sayisi):
        secilenler.append((dizi, "ANOMALİ"))
    rastgele.shuffle(secilenler)

    bloklar = {}
    for numara, blok in enumerate(secilenler, 1):
        bloklar[f"blok_{numara:02d}"] = blok
    return bloklar


def beklenenleri_yaz(beklenenler):
    adlar = []
    for olay in beklenenler:
        if olay == BLOK_BITTI:
            adlar.append("son")
        else:
            adlar.append(str(olay))
    return ", ".join(adlar)


# Her adımda rastgele bir bloğun sıradaki olayını okur ve kontrol eder.
def akisi_izle(izleyici, bloklar, rastgele, bekle):
    kalan_olaylar = {}
    for blok, (dizi, gercek) in bloklar.items():
        kalan_olaylar[blok] = list(dizi)
    alarm_verenler = set()
    while kalan_olaylar:
        blok = rastgele.choice(list(kalan_olaylar))
        if kalan_olaylar[blok]:
            olay = kalan_olaylar[blok].pop(0)
            olay_adi = f"olay {olay:2d}"
        else:
            olay = BLOK_BITTI
            olay_adi = "blok sonu"
            del kalan_olaylar[blok]

        alarm, beklenenler = izleyici.olay_geldi(blok, olay)
        if alarm:
            alarm_verenler.add(blok)
            liste = beklenenleri_yaz(beklenenler)
            print(f"  [ALARM] {blok}  {olay_adi:9s}  beklenenler: {liste}")
        else:
            print(f"  [ ok  ] {blok}  {olay_adi}")
        time.sleep(bekle)
    return alarm_verenler


def sonuclari_yazdir(bloklar, alarm_verenler):
    print("\nSONUÇ\n  blok      karar     gerçek")
    dogru_sayisi = 0
    for blok, (dizi, gercek) in bloklar.items():
        if blok in alarm_verenler:
            karar = "ANOMALİ"
        else:
            karar = "normal"

        if karar == gercek:
            dogru_sayisi += 1
            yorum = "doğru"
        else:
            yorum = "YANLIŞ"
        print(f"  {blok}   {karar:8s}  {gercek:8s}  {yorum}")
    print(f"\n  {dogru_sayisi}/{len(bloklar)} blok doğru sınıflandırıldı")


def secenekleri_oku():
    secenekler = argparse.ArgumentParser()
    secenekler.add_argument("--model", default="LSTM")      # LSTM veya MLP
    secenekler.add_argument("--normal", type=int, default=4)        # blok sayısı
    secenekler.add_argument("--anomali", type=int, default=4)       # blok sayısı
    secenekler.add_argument("--bekle", type=float, default=0.03)    # saniye
    secenekler.add_argument("--tohum", type=int, default=1)     # bloklar değişir
    return secenekler.parse_args()


def main():
    secenek = secenekleri_oku()
    rastgele = random.Random(secenek.tohum)
    model, k = modeli_yukle(secenek.model, tohum=0)
    bloklar = bloklari_sec(rastgele, secenek.normal, secenek.anomali)

    print(f"Model: {secenek.model}   h={H}   k={k}   {len(bloklar)} blok\n")
    izleyici = AnomaliIzleyici(model, k)
    alarm_verenler = akisi_izle(izleyici, bloklar, rastgele, secenek.bekle)
    sonuclari_yazdir(bloklar, alarm_verenler)


if __name__ == "__main__":
    main()
