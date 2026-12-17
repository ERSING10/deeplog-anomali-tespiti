# 1. adım: en iyi learning rate ve batch size değerlerini bulur.
# Test verisi okunmaz, yalnızca doğrulama kaybına bakılır.
import numpy as np

from egitim import erken_durdurarak_egit, hepsini_calistir
from modeller import MODELLER, model_kur
from veri import H, dizileri_oku, egitim_dogrulama_ayir, json_oku, json_yaz, pencere_tablosu

LEARNING_RATES = [0.0003, 0.001, 0.003]
BATCH_SIZES = [128, 256]
SEEDS = [0, 1, 2]


def ayari_dene(deney):
    model_adi, learning_rate, batch_size, seed = deney
    egitim, dogrulama = egitim_dogrulama_ayir(dizileri_oku("hdfs_train"))
    egitim = pencere_tablosu(egitim, H, isaretli=True)
    dogrulama = pencere_tablosu(dogrulama, H, isaretli=True)

    model = model_kur(model_adi, H, seed)
    gecmis = erken_durdurarak_egit(model, egitim, dogrulama, learning_rate, batch_size)
    return {"model": model_adi, "learning_rate": learning_rate, "batch_size": batch_size,
            "seed": seed, "gecmis": gecmis}


# Bir eğitimin geçmişindeki en düşük doğrulama kaybı
def en_dusuk_kayip(gecmis):
    return min(dogrulama_kaybi for egitim_kaybi, dogrulama_kaybi in gecmis)


# Aynı ayarın üç seed'deki ortalama kaybı
def ortalama_kayip(kayitlar, model_adi, learning_rate, batch_size):
    kayiplar = []
    for kayit in kayitlar:
        ayar = (kayit["model"], kayit["learning_rate"], kayit["batch_size"])
        if ayar == (model_adi, learning_rate, batch_size):
            kayiplar.append(en_dusuk_kayip(kayit["gecmis"]))
    return np.mean(kayiplar)


# Kaybı en düşük olan (learning rate, batch size) çiftini döndürür.
def secilen_ayar(model_adi):
    kayitlar = json_oku("ayar_deneme.json")
    en_iyi_ayar = None
    en_iyi_kayip = float("inf")
    for learning_rate in LEARNING_RATES:
        for batch_size in BATCH_SIZES:
            kayip = ortalama_kayip(kayitlar, model_adi, learning_rate, batch_size)
            if kayip < en_iyi_kayip:
                en_iyi_kayip = kayip
                en_iyi_ayar = (learning_rate, batch_size)
    return en_iyi_ayar


def deney_listesi():
    deneyler = []
    for model_adi in MODELLER:
        for learning_rate in LEARNING_RATES:
            for batch_size in BATCH_SIZES:
                for seed in SEEDS:
                    deneyler.append((model_adi, learning_rate, batch_size, seed))
    return deneyler


def main():
    kayitlar = hepsini_calistir(ayari_dene, deney_listesi())
    json_yaz("ayar_deneme.json", kayitlar)
    for model_adi in MODELLER:
        learning_rate, batch_size = secilen_ayar(model_adi)
        print(f"{model_adi}: learning rate={learning_rate}, batch size={batch_size}")


if __name__ == "__main__":
    main()
