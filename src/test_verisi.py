# Test bloklarını tutar, anomalileri gruplara ayırır ve başarıyı ölçer.
import numpy as np

from basit_yontemler import yeni_olay_var_mi
from degerlendirme import BlokSeti, metrik_hesapla
from veri import H, dizileri_oku


class TestVerisi:
    def __init__(self, egitim):
        self.normal = BlokSeti(dizileri_oku("hdfs_test_normal"))
        self.anomali = BlokSeti(dizileri_oku("hdfs_test_abnormal"))
        self.bilinen_olaylar = set()
        for dizi in egitim:
            self.bilinen_olaylar.update(dizi)
        self.en_kisa_uzunluk = min(len(dizi) for dizi in egitim)

        self.anomalileri_grupla()
        self.yeni_normalleri_bul(egitim)

    # Her anomali tek bir gruba girer: yeni olaylı, kısa veya zor.
    def anomalileri_grupla(self):
        yeni_olayli = []
        uzunluklar = []
        for dizi in self.anomali.diziler:
            yeni_olayli.append(yeni_olay_var_mi(dizi, self.bilinen_olaylar))
            uzunluklar.append(len(dizi))
        yeni_olayli = np.array(yeni_olayli)
        uzunluklar = np.array(uzunluklar)

        kisa = uzunluklar < self.en_kisa_uzunluk
        self.en_fazla_10_olayli = uzunluklar <= H
        self.gruplar = {
            "yeni_olay": yeni_olayli,
            "kisa": kisa & ~yeni_olayli,
            "zor": ~kisa & ~yeni_olayli,
        }

    # Eğitimde birebir aynısı bulunmayan normal test blokları
    def yeni_normalleri_bul(self, egitim):
        egitim_dizileri = set(egitim)
        egitimde_yok = []
        for dizi in self.normal.diziler:
            egitimde_yok.append(dizi not in egitim_dizileri)
        self.egitimde_yok = np.array(egitimde_yok)

    # otomatik=True: 10 veya daha az olaylı her blok doğrudan anomali sayılır.
    def olc(self, normal_siralar, anomali_siralar, k, otomatik=False):
        normal_alarm = normal_siralar > k
        anomali_alarm = anomali_siralar > k
        if otomatik:
            anomali_alarm = anomali_alarm | self.en_fazla_10_olayli

        TP = self.anomali.blok_sayisi(anomali_alarm)
        FP = self.normal.blok_sayisi(normal_alarm)
        sonuc = metrik_hesapla(TP, FP, self.anomali.toplam)
        sonuc["k"] = k

        for grup, uyeler in self.gruplar.items():
            yakalanan = anomali_alarm & uyeler
            sonuc[f"yakalanan_{grup}"] = self.anomali.blok_sayisi(yakalanan)

        yeni_dizide_alarm = normal_alarm & self.egitimde_yok
        sonuc["FP_yeni_dizi"] = self.normal.blok_sayisi(yeni_dizide_alarm)
        return sonuc
