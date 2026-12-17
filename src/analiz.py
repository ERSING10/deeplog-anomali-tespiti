# 4. adım: son modelleri inceler ve basit yöntemlerle karşılaştırır.
# Önce deneyler.py ve son_egitim.py çalıştırılmalıdır.
import numpy as np
import torch
import torch.nn as nn

from basit_yontemler import NGram, kurala_gore_anomali_mi
from degerlendirme import K_DEGERLERI, BlokSeti, en_kotu_siralar, k_sec, metrik_hesapla
from modeller import MODELLER, modeli_yukle
from test_verisi import TestVerisi
from veri import BLOK_BITTI, DOLGU, H, SINIF_SAYISI
from veri import dizileri_oku, egitim_dogrulama_ayir, json_oku, json_yaz


# Eğitimde hiç geçmeyen olayları modelin tahminlerinden çıkarır.
class MaskeliModel(nn.Module):
    def __init__(self, model, bilinen_olaylar):
        super().__init__()
        self.model = model
        self.yasakli = torch.ones(SINIF_SAYISI, dtype=torch.bool)
        self.yasakli[BLOK_BITTI] = False
        for olay in bilinen_olaylar:
            self.yasakli[olay] = False

    def forward(self, pencereler):
        puanlar = self.model(pencereler)
        return puanlar.masked_fill(self.yasakli, -1e9)


# İşaretli yolun eklerinden biri çıkarılırsa ne olur?
def kosula_gore_siralar(model, bloklar, kosul, bilinen_olaylar):
    diziler = bloklar.diziler
    if kosul == "tam":
        return en_kotu_siralar(model, diziler, H, isaretli=True)
    if kosul == "maskeli":
        maskeli_model = MaskeliModel(model, bilinen_olaylar)
        return en_kotu_siralar(maskeli_model, diziler, H, isaretli=True)

    if kosul == "son_yok":
        diziler = [(DOLGU,) * H + dizi for dizi in diziler]
    if kosul == "dolgu_yok":
        diziler = [dizi + (BLOK_BITTI,) for dizi in diziler]
    return en_kotu_siralar(model, diziler, H, isaretli=False)


def modelleri_incele(test):
    bilinen = test.bilinen_olaylar
    sonuclar = []
    for model_adi in MODELLER:
        for tohum in range(5):
            model, secilen_k = modeli_yukle(model_adi, tohum)
            for kosul in ["tam", "son_yok", "dolgu_yok", "maskeli"]:
                normal = kosula_gore_siralar(model, test.normal, kosul, bilinen)
                anomali = kosula_gore_siralar(model, test.anomali, kosul, bilinen)
                sonuc = {"model": model_adi, "tohum": tohum, "kosul": kosul}
                sonuc["secilen"] = test.olc(normal, anomali, secilen_k)
                sonuc["k9"] = test.olc(normal, anomali, 9)
                sonuclar.append(sonuc)
            print(model_adi, tohum, "bitti", flush=True)
    return sonuclar


# k doğrulamayla seçilir, sonra N-gram bütün normal bloklarla kurulur.
def ngram_incele(normal_bloklar, test, isaretli):
    egitim, dogrulama = egitim_dogrulama_ayir(normal_bloklar)
    dogrulama = BlokSeti(dogrulama)
    ngram = NGram(egitim, isaretli)
    dogrulama_siralari = ngram.en_kotu_siralar(dogrulama.diziler)
    dogrulama_alarm = dogrulama.alarm_listesi(dogrulama_siralari)
    secilen_k = k_sec(dogrulama_alarm, dogrulama.toplam)

    ngram = NGram(normal_bloklar, isaretli)
    normal = ngram.en_kotu_siralar(test.normal.diziler)
    anomali = ngram.en_kotu_siralar(test.anomali.diziler)

    tum_k = []
    tum_k_otomatik = []
    for k in K_DEGERLERI:
        tum_k.append(test.olc(normal, anomali, k))
        tum_k_otomatik.append(test.olc(normal, anomali, k, otomatik=True))

    return {"secilen_k": secilen_k, "dogrulama_alarm": dogrulama_alarm,
            "tum_k": tum_k, "tum_k_otomatik": tum_k_otomatik}


def kuralin_alarmlari(bloklar, test):
    bilinen = test.bilinen_olaylar
    en_kisa = test.en_kisa_uzunluk
    alarmlar = []
    for dizi in bloklar.diziler:
        alarmlar.append(kurala_gore_anomali_mi(dizi, bilinen, en_kisa))
    return bloklar.blok_sayisi(np.array(alarmlar))


def kurali_incele(test):
    TP = kuralin_alarmlari(test.anomali, test)
    FP = kuralin_alarmlari(test.normal, test)
    return metrik_hesapla(TP, FP, test.anomali.toplam)


# k seçerken %0,5 yerine %0,1 veya %1 alarma izin verilseydi ne olurdu?
def alarm_sinirini_incele():
    veri = json_oku("sonuclar.json")
    bloklar = veri["blok"]
    sonuclar = []
    for sinir in [0.001, 0.005, 0.01]:
        for model_adi in MODELLER:
            satir = {"sinir": sinir, "model": model_adi,
                     "k": [], "precision": [], "recall": [], "f1": []}
            for deney in veri["deneyler"]:
                if (deney["model"], deney["h"], deney["isaretli"]) != (model_adi, H, True):
                    continue
                k = k_sec(deney["dogrulama_alarm"], bloklar["dogrulama"], sinir)
                TP = deney["TP"][k - 1]
                FP = deney["FP"][k - 1]
                metrik = metrik_hesapla(TP, FP, bloklar["anomali"])
                satir["k"].append(k)
                for olcut in ["precision", "recall", "f1"]:
                    satir[olcut].append(metrik[olcut])
            sonuclar.append(satir)
    return sonuclar


# Makaledeki FP ve FN, hangi anomali sayısıyla makaledeki F1'i veriyor?
def makaleyi_kontrol_et():
    makale_sonuclari = [
        ("PCA", 277, 5400),
        ("IM", 2122, 1217),
        ("N-gram", 1360, 739),
        ("DeepLog", 833, 619),
    ]
    sonuclar = {}
    for yontem, FP, FN in makale_sonuclari:
        sonuclar[yontem] = {}
        for anomali_sayisi in [15200, 16838]:
            TP = anomali_sayisi - FN
            metrik = metrik_hesapla(TP, FP, anomali_sayisi)
            sonuclar[yontem][str(anomali_sayisi)] = metrik
    return sonuclar


def main():
    normal_bloklar = dizileri_oku("hdfs_train")
    test = TestVerisi(normal_bloklar)

    # Her anomali grubunda kaç blok ve kaç farklı dizi var?
    grup_blok = {}
    grup_farkli_dizi = {}
    for grup, uyeler in test.gruplar.items():
        grup_blok[grup] = test.anomali.blok_sayisi(uyeler)
        grup_farkli_dizi[grup] = int(uyeler.sum())

    ngram = {}
    ngram["sade"] = ngram_incele(normal_bloklar, test, isaretli=False)
    ngram["isaretli"] = ngram_incele(normal_bloklar, test, isaretli=True)

    sonuc = {}
    sonuc["grup_blok"] = grup_blok
    sonuc["grup_farkli_dizi"] = grup_farkli_dizi
    sonuc["normal_yeni_dizi"] = test.normal.blok_sayisi(test.egitimde_yok)
    sonuc["modeller"] = modelleri_incele(test)
    sonuc["ngram"] = ngram
    sonuc["kural"] = kurali_incele(test)
    sonuc["alarm_siniri"] = alarm_sinirini_incele()
    sonuc["makale_aritmetigi"] = makaleyi_kontrol_et()
    json_yaz("analiz.json", sonuc)


if __name__ == "__main__":
    main()
