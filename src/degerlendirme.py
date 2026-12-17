# Hangi blokların anomali olduğuna karar verir ve başarıyı ölçer.
# Gerçek olay modelin ilk k tahmininde yoksa blok anomalidir.
from collections import Counter

import numpy as np
import torch

from veri import pencerele

K_DEGERLERI = list(range(1, 16))
IZIN_VERILEN_ALARM = 0.005      # normal doğrulama bloklarının en fazla %0,5'i


# Gerçek olay, modelin tahmin listesinde kaçıncı sırada? (1 = ilk tahmin)
# Pencereler toplu hesaplanır; tek tek bakmak çok yavaş olurdu.
@torch.no_grad()
def siralari_bul(model, X, y):
    siralar = []
    for X_parca, y_parca in zip(X.split(8192), y.split(8192)):
        puanlar = model(X_parca)
        gercek_olayin_puani = puanlar.gather(1, y_parca[:, None])
        daha_yuksek_puanlilar = (puanlar > gercek_olayin_puani).sum(1)
        siralar.extend((daha_yuksek_puanlilar + 1).tolist())
    return siralar


# Her farklı pencereyi bir kez hesaplar: {pencere: gerçek olayın sırası}
def pencere_siralari(model, pencereler):
    farkli_pencereler = list(dict.fromkeys(pencereler))     # tekrarları atar
    X, y = [], []
    for onceki_olaylar, siradaki_olay in farkli_pencereler:
        X.append(onceki_olaylar)
        y.append(siradaki_olay)
    siralar = siralari_bul(model, torch.tensor(X), torch.tensor(y))
    return dict(zip(farkli_pencereler, siralar))


# Her bloğun en kötü sırasını döndürür (pencere çıkmayan blokta 0).
def en_kotu_siralar(model, diziler, h, isaretli):
    model.eval()
    tum_pencereler = []
    for dizi in diziler:
        tum_pencereler.extend(pencerele(dizi, h, isaretli))
    pencerenin_sirasi = pencere_siralari(model, tum_pencereler)

    en_kotuler = []
    for dizi in diziler:
        en_kotu = 0
        for pencere in pencerele(dizi, h, isaretli):
            en_kotu = max(en_kotu, pencerenin_sirasi[pencere])
        en_kotuler.append(en_kotu)
    return np.array(en_kotuler)


# Aynı blokları bir kez tutar, kaç kez geçtiklerini "adet"te saklar (hız için).
class BlokSeti:
    def __init__(self, diziler):
        sayim = Counter(diziler)
        self.diziler = list(sayim.keys())
        self.adet = np.array(list(sayim.values()))
        self.toplam = len(diziler)

    # Seçilen farklı diziler toplam kaç blok ediyor?
    def blok_sayisi(self, secim):
        return int(self.adet[secim].sum())

    # k = 1, 2, ..., 15 için alarm veren blok sayıları
    def alarm_listesi(self, siralar):
        alarmlar = []
        for k in K_DEGERLERI:
            alarmlar.append(self.blok_sayisi(siralar > k))
        return alarmlar


# Modelin her k değerinde kaç bloğa alarm verdiğini döndürür.
def alarmlari_say(model, diziler, h, isaretli):
    bloklar = BlokSeti(diziler)
    siralar = en_kotu_siralar(model, bloklar.diziler, h, isaretli)
    return bloklar.alarm_listesi(siralar)


# Doğrulamada izin verilenden fazla alarm vermeyen en küçük k.
def k_sec(dogrulama_alarmlari, blok_sayisi, izin=IZIN_VERILEN_ALARM):
    for k, alarm in zip(K_DEGERLERI, dogrulama_alarmlari):
        if alarm / blok_sayisi <= izin:
            return k
    return K_DEGERLERI[-1]


# TP: yakalanan anomali, FP: yanlış alarm, FN: kaçan anomali
def metrik_hesapla(TP, FP, anomali_sayisi):
    FN = anomali_sayisi - TP
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f1 = 2 * precision * recall / (precision + recall)
    return {"TP": TP, "FP": FP, "FN": FN,
            "precision": precision, "recall": recall, "f1": f1}
