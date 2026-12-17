# 5. adım: rapordaki grafikleri sonuclar.json dosyasından çizer.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from degerlendirme import metrik_hesapla
from veri import SONUC_KLASORU, json_oku

RENK = {"LSTM": "#2a78d6", "MLP": "#d95926"}
ISARET = {"LSTM": "o", "MLP": "s"}
GRI = "#8a8a8a"
YOLLAR = [("Sade yol", False), ("İşaretli yol", True)]

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
})


def kaydet(fig, ad):
    klasor = SONUC_KLASORU / "grafikler"
    klasor.mkdir(exist_ok=True)
    fig.savefig(klasor / f"{ad}.png")
    plt.close(fig)


def deneyleri_bul(veri, model_adi, h, isaretli):
    aranan = (model_adi, h, isaretli)
    bulunanlar = []
    for deney in veri["deneyler"]:
        if (deney["model"], deney["h"], deney["isaretli"]) == aranan:
            bulunanlar.append(deney)
    return bulunanlar


# Bir deneyin verilen k ile ölçütü ("precision", "recall" veya "f1")
def olcut_degeri(veri, deney, k, olcut):
    TP = deney["TP"][k - 1]
    FP = deney["FP"][k - 1]
    metrik = metrik_hesapla(TP, FP, veri["blok"]["anomali"])
    return metrik[olcut]


# Her k için beş eğitimin ortalaması ve standart sapması
def k_egrisi(veri, model_adi, isaretli, olcut):
    tablo = []
    for deney in deneyleri_bul(veri, model_adi, 10, isaretli):
        satir = []
        for k in veri["k_degerleri"]:
            satir.append(olcut_degeri(veri, deney, k, olcut))
        tablo.append(satir)
    tablo = np.array(tablo)
    return tablo.mean(axis=0), tablo.std(axis=0, ddof=1)


# Ortalamayı çizgiyle, standart sapmayı gölgeyle gösterir.
def egri_ciz(ax, model_adi, x, ortalama, alt, ust, isaret_boyu, kalinlik):
    renk = RENK[model_adi]
    ax.plot(x, ortalama, color=renk, marker=ISARET[model_adi],
            ms=isaret_boyu, lw=kalinlik, label=model_adi)
    ax.fill_between(x, alt, ust, color=renk, alpha=0.18, lw=0)


# Bir eğitimin eğitim ve doğrulama kaybını çizer, saklanan modeli işaretler.
def ogrenme_egrisi_ciz(ax, deney):
    model_adi = deney["model"]
    egitim_kaybi = []
    dogrulama_kaybi = []
    for egitim, dogrulama in deney["gecmis"]:
        egitim_kaybi.append(egitim)
        dogrulama_kaybi.append(dogrulama)

    epochlar = np.arange(1, len(egitim_kaybi) + 1)
    en_iyi = np.argmin(dogrulama_kaybi)
    ax.plot(epochlar, egitim_kaybi, color=GRI, lw=0.8, ls="--", alpha=0.8)
    ax.plot(epochlar, dogrulama_kaybi, color=RENK[model_adi], lw=1.1, alpha=0.8)
    ax.plot(epochlar[en_iyi], dogrulama_kaybi[en_iyi], color=RENK[model_adi],
            marker=ISARET[model_adi], ms=4, mec="white", mew=0.6, zorder=4)


# Şekil 3: öğrenme eğrileri
def kayip_grafigi(veri):
    fig, eksenler = plt.subplots(
        1, 2, figsize=(3.45, 2.0), sharey=True, layout="constrained")
    for ax, model_adi in zip(eksenler, RENK):
        for deney in deneyleri_bul(veri, model_adi, 10, True):
            ogrenme_egrisi_ciz(ax, deney)

        ax.plot([], [], color=GRI, lw=1, ls="--", label="Eğitim")
        ax.plot([], [], color=RENK[model_adi], lw=1.4, label="Doğrulama")
        ax.set_title(model_adi)
        ax.set_xlabel("Epok")
        ax.set_ylim(0.235, 0.33)
        ax.legend(frameon=False, loc="upper right", handlelength=1.6)
    eksenler[0].set_ylabel("Çapraz entropi kaybı")
    kaydet(fig, "kayip")


# Şekil 4: k değerinin F1 skoruna etkisi
def k_grafigi(veri):
    k_degerleri = veri["k_degerleri"]
    fig, eksenler = plt.subplots(
        2, 1, figsize=(3.45, 3.7), sharex=True, layout="constrained")
    for ax, (baslik, isaretli) in zip(eksenler, YOLLAR):
        for model_adi in RENK:
            ortalama, sapma = k_egrisi(veri, model_adi, isaretli, "f1")
            alt = ortalama - sapma
            ust = ortalama + sapma
            egri_ciz(ax, model_adi, k_degerleri, ortalama, alt, ust, 4, 1.6)
        ax.set_title(baslik)
        ax.set_ylabel("F1 skoru")
        ax.set_ylim(0, 1.02)
        ax.set_xticks(k_degerleri)
    eksenler[0].legend(frameon=False, loc="lower right", ncols=2)
    eksenler[1].set_xlabel("Aday sayısı (k)")
    kaydet(fig, "f1_k")


# Şekil 5: k değerinin kesinlik ve duyarlılığa etkisi (işaretli yol)
def kesinlik_duyarlilik_grafigi(veri):
    k_degerleri = veri["k_degerleri"]
    olcutler = [("precision", "Kesinlik (P)"), ("recall", "Duyarlılık (R)")]
    fig, eksenler = plt.subplots(
        1, 2, figsize=(3.45, 1.95), sharey=True, layout="constrained")
    for ax, (olcut, baslik) in zip(eksenler, olcutler):
        for model_adi in RENK:
            ortalama, sapma = k_egrisi(veri, model_adi, True, olcut)
            alt = ortalama - sapma
            ust = np.minimum(ortalama + sapma, 1)
            egri_ciz(ax, model_adi, k_degerleri, ortalama, alt, ust, 3, 1.4)
        ax.set_title(baslik)
        ax.set_xlabel("Aday sayısı (k)")
        ax.set_ylim(0, 1.03)
        ax.set_xticks([1, 5, 9, 15])
    eksenler[0].legend(frameon=False, loc="lower right")
    kaydet(fig, "pr_k")


# Bir h değerindeki üç eğitimin F1 skorları
def h_skorlari(veri, model_adi, h, isaretli):
    skorlar = []
    for deney in deneyleri_bul(veri, model_adi, h, isaretli):
        if deney["seed"] < 3:
            skor = olcut_degeri(veri, deney, deney["secilen_k"], "f1")
            skorlar.append(skor)
    return skorlar


# Küçük noktalar tek tek eğitimleri, çizgi ortalamayı gösterir.
def h_egrisi_ciz(ax, veri, model_adi, isaretli, h_degerleri, kayma):
    renk = RENK[model_adi]
    ortalamalar = []
    for h in h_degerleri:
        skorlar = h_skorlari(veri, model_adi, h, isaretli)
        ortalamalar.append(np.mean(skorlar))
        x = [h + kayma] * len(skorlar)
        ax.scatter(x, skorlar, s=9, color=renk, alpha=0.45, lw=0, zorder=2)
    ax.plot(h_degerleri, ortalamalar, color=renk, marker=ISARET[model_adi],
            ms=4.5, lw=1.6, label=model_adi, zorder=3)


# Şekil 6: pencere boyutunun F1 skoruna etkisi
def h_grafigi(veri):
    h_degerleri = [3, 5, 8, 10, 12]
    fig, eksenler = plt.subplots(
        2, 1, figsize=(3.45, 3.5), sharex=True, layout="constrained")
    for ax, (baslik, isaretli) in zip(eksenler, YOLLAR):
        # Kayma, iki modelin noktaları üst üste binmesin diye var.
        h_egrisi_ciz(ax, veri, "LSTM", isaretli, h_degerleri, kayma=-0.13)
        h_egrisi_ciz(ax, veri, "MLP", isaretli, h_degerleri, kayma=0.13)
        ax.set_title(baslik)
        ax.set_ylabel("F1 skoru")
        ax.set_ylim(0.6, 1.0)
        ax.set_xticks(h_degerleri)
    eksenler[0].legend(frameon=False, loc="upper right", ncols=2)
    eksenler[1].set_xlabel("Pencere boyutu (h)")
    kaydet(fig, "f1_h")


def main():
    veri = json_oku("sonuclar.json")
    kayip_grafigi(veri)
    k_grafigi(veri)
    kesinlik_duyarlilik_grafigi(veri)
    h_grafigi(veri)


if __name__ == "__main__":
    main()
