# Karşılaştırma için iki basit yöntem: N-gram ve öğrenmesiz kural
from collections import Counter, defaultdict

import numpy as np

from veri import isaretle

GORULMEDI = 99      # bu geçiş eğitimde hiç yok


# N-gram (N=1): sıradaki olayı yalnızca bir önceki olaya bakarak tahmin eder.
class NGram:
    def __init__(self, egitim, isaretli):
        self.isaretli = isaretli
        # gecisler[5][22]: 5'ten sonra kaç kez 22 gelmiş
        self.gecisler = defaultdict(Counter)
        for dizi in egitim:
            for onceki, gelen in self.ikililer(dizi):
                self.gecisler[onceki][gelen] += 1

    def ikililer(self, dizi):
        if self.isaretli:
            dizi = isaretle(dizi, h=1)
        return zip(dizi, dizi[1:])

    # Önceki olaydan sonra en sık gelenler arasında, gelen olay kaçıncı?
    def sirasi(self, onceki, gelen):
        en_siktan_seyrege = self.gecisler[onceki].most_common()
        for sira, (olay, adet) in enumerate(en_siktan_seyrege, 1):
            if olay == gelen:
                return sira
        return GORULMEDI

    def en_kotu_siralar(self, diziler):
        en_kotuler = []
        for dizi in diziler:
            en_kotu = 0
            for onceki, gelen in self.ikililer(dizi):
                en_kotu = max(en_kotu, self.sirasi(onceki, gelen))
            en_kotuler.append(en_kotu)
        return np.array(en_kotuler)


# Eğitimde hiç görülmemiş bir olay içeriyor mu?
def yeni_olay_var_mi(dizi, bilinen_olaylar):
    for olay in dizi:
        if olay not in bilinen_olaylar:
            return True
    return False


# Öğrenmesiz kural: blok çok kısaysa veya yeni olay içeriyorsa anomali.
def kurala_gore_anomali_mi(dizi, bilinen_olaylar, en_kisa_uzunluk):
    if len(dizi) < en_kisa_uzunluk:
        return True
    return yeni_olay_var_mi(dizi, bilinen_olaylar)
