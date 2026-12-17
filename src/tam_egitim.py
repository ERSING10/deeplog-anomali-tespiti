# 3. adım: modelleri 4.855 normal bloğun tamamıyla yeniden eğitir.
# Epoch sayısı ve k, deneyler.py'de belirlenmiştir; burada değişmez.
from ayar_deneme import secilen_ayar
from degerlendirme import alarmlari_say, metrik_hesapla
from egitim import hepsini_calistir, sabit_epoch_egit
from modeller import model_kur, modeli_kaydet
from veri import H, SONUC_KLASORU, dizileri_oku, json_oku, json_yaz, pencere_tablosu


# Doğrulama kaybının en düşük olduğu epoch (1'den başlar)
def en_iyi_epoch(gecmis):
    dogrulama_kayiplari = [dogrulama_kaybi for egitim_kaybi, dogrulama_kaybi in gecmis]
    en_dusuk = min(dogrulama_kayiplari)
    return dogrulama_kayiplari.index(en_dusuk) + 1


def egit_ve_test_et(deney):
    model_adi = deney["model"]
    isaretli = deney["isaretli"]
    seed = deney["seed"]
    secilen_k = deney["secilen_k"]
    epoch = en_iyi_epoch(deney["gecmis"])
    learning_rate, batch_size = secilen_ayar(model_adi)

    # 1) Modeli eğit
    egitim = pencere_tablosu(dizileri_oku("hdfs_train"), H, isaretli)
    model = model_kur(model_adi, H, seed)
    sabit_epoch_egit(model, egitim, learning_rate, batch_size, epoch)
    if isaretli:
        modeli_kaydet(model, model_adi, H, seed, secilen_k)

    # 2) Test et
    test_normal = dizileri_oku("hdfs_test_normal")
    test_anomali = dizileri_oku("hdfs_test_abnormal")
    FP = alarmlari_say(model, test_normal, H, isaretli)
    TP = alarmlari_say(model, test_anomali, H, isaretli)

    # 3) Makaledeki k = 9 ve seçilen k için başarıyı hesapla
    sonuc = {"model": model_adi, "isaretli": isaretli, "seed": seed,
             "epoch": epoch, "secilen_k": secilen_k}
    for ad, k in [("k9", 9), ("secilen", secilen_k)]:
        sonuc[ad] = metrik_hesapla(TP[k - 1], FP[k - 1], len(test_anomali))
    return sonuc


def main():
    (SONUC_KLASORU / "modeller").mkdir(exist_ok=True)
    ana_deneyler = []
    for deney in json_oku("sonuclar.json")["deneyler"]:
        if deney["h"] == H:
            ana_deneyler.append(deney)
    json_yaz("tam_egitim.json", hepsini_calistir(egit_ve_test_et, ana_deneyler))


if __name__ == "__main__":
    main()
