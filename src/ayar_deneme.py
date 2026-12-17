# 1. adım: en iyi öğrenme hızını ve yığın boyutunu bulur.
# Test verisi okunmaz, yalnızca doğrulama kaybına bakılır.
import numpy as np

from egitim import erken_durdurarak_egit, hepsini_calistir
from modeller import MODELLER, model_kur
from veri import H, dizileri_oku, egitim_dogrulama_ayir, json_oku, json_yaz, pencere_tablosu

HIZLAR = [0.0003, 0.001, 0.003]
YIGINLAR = [128, 256]
TOHUMLAR = [0, 1, 2]


def ayari_dene(deney):
    model_adi, hiz, yigin, tohum = deney
    egitim, dogrulama = egitim_dogrulama_ayir(dizileri_oku("hdfs_train"))
    egitim = pencere_tablosu(egitim, H, isaretli=True)
    dogrulama = pencere_tablosu(dogrulama, H, isaretli=True)

    model = model_kur(model_adi, H, tohum)
    gecmis = erken_durdurarak_egit(model, egitim, dogrulama, hiz, yigin)
    return {"model": model_adi, "hiz": hiz, "yigin": yigin,
            "tohum": tohum, "gecmis": gecmis}


# Bir eğitimin geçmişindeki en düşük doğrulama kaybı
def en_dusuk_kayip(gecmis):
    return min(dogrulama_kaybi for egitim_kaybi, dogrulama_kaybi in gecmis)


# Aynı ayarın üç tohumdaki ortalama kaybı
def ortalama_kayip(kayitlar, model_adi, hiz, yigin):
    kayiplar = []
    for kayit in kayitlar:
        ayar = (kayit["model"], kayit["hiz"], kayit["yigin"])
        if ayar == (model_adi, hiz, yigin):
            kayiplar.append(en_dusuk_kayip(kayit["gecmis"]))
    return np.mean(kayiplar)


# Kaybı en düşük olan (öğrenme hızı, yığın) çiftini döndürür.
def secilen_ayar(model_adi):
    kayitlar = json_oku("ayar_deneme.json")
    en_iyi_ayar = None
    en_iyi_kayip = float("inf")
    for hiz in HIZLAR:
        for yigin in YIGINLAR:
            kayip = ortalama_kayip(kayitlar, model_adi, hiz, yigin)
            if kayip < en_iyi_kayip:
                en_iyi_kayip = kayip
                en_iyi_ayar = (hiz, yigin)
    return en_iyi_ayar


def deney_listesi():
    deneyler = []
    for model_adi in MODELLER:
        for hiz in HIZLAR:
            for yigin in YIGINLAR:
                for tohum in TOHUMLAR:
                    deneyler.append((model_adi, hiz, yigin, tohum))
    return deneyler


def main():
    kayitlar = hepsini_calistir(ayari_dene, deney_listesi())
    json_yaz("ayar_deneme.json", kayitlar)
    for model_adi in MODELLER:
        hiz, yigin = secilen_ayar(model_adi)
        print(f"{model_adi}: seçilen hız={hiz}, yığın={yigin}")


if __name__ == "__main__":
    main()
