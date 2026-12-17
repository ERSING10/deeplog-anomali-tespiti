# 2. adım: iki modeli farklı pencere boyutlarıyla eğitir ve test eder.
# Önce ayar_deneme.py çalıştırılmalıdır.
import time

from ayar_deneme import secilen_ayar
from degerlendirme import K_DEGERLERI, alarmlari_say, k_sec
from egitim import erken_durdurarak_egit, hepsini_calistir
from modeller import MODELLER, model_kur
from veri import H, dizileri_oku, egitim_dogrulama_ayir, json_yaz, pencere_tablosu

DIGER_H = [3, 5, 8, 12]     # pencere boyutunun etkisi için, 3 seed


def deneyi_calistir(deney):
    model_adi, h, isaretli, seed = deney
    learning_rate, batch_size = secilen_ayar(model_adi)
    egitim, dogrulama = egitim_dogrulama_ayir(dizileri_oku("hdfs_train"))

    # 1) Modeli eğit
    baslangic = time.time()
    model = model_kur(model_adi, h, seed)
    gecmis = erken_durdurarak_egit(
        model,
        pencere_tablosu(egitim, h, isaretli),
        pencere_tablosu(dogrulama, h, isaretli),
        learning_rate,
        batch_size,
    )
    sure = time.time() - baslangic

    # 2) k değerini seç (yalnızca doğrulama bloklarıyla)
    dogrulama_alarm = alarmlari_say(model, dogrulama, h, isaretli)
    secilen_k = k_sec(dogrulama_alarm, len(dogrulama))

    # 3) Test et
    FP = alarmlari_say(model, dizileri_oku("hdfs_test_normal"), h, isaretli)
    TP = alarmlari_say(model, dizileri_oku("hdfs_test_abnormal"), h, isaretli)

    return {
        "model": model_adi,
        "h": h,
        "isaretli": isaretli,
        "seed": seed,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "egitim_suresi_sn": sure,
        "gecmis": gecmis,
        "dogrulama_alarm": dogrulama_alarm,
        "secilen_k": secilen_k,
        "FP": FP,
        "TP": TP,
    }


def deney_listesi():
    deneyler = []
    for model_adi in MODELLER:
        for isaretli in [False, True]:
            for seed in range(5):
                deneyler.append((model_adi, H, isaretli, seed))
            for h in DIGER_H:
                for seed in range(3):
                    deneyler.append((model_adi, h, isaretli, seed))
    return sorted(deneyler)


def blok_sayilari():
    egitim, dogrulama = egitim_dogrulama_ayir(dizileri_oku("hdfs_train"))
    normaller = dizileri_oku("hdfs_test_normal")
    anomaliler = dizileri_oku("hdfs_test_abnormal")

    kisa_anomali_sayisi = 0
    for dizi in anomaliler:
        if len(dizi) <= H:
            kisa_anomali_sayisi += 1

    return {"dogrulama": len(dogrulama), "normal": len(normaller),
            "anomali": len(anomaliler), "kisa_anomali": kisa_anomali_sayisi}


def main():
    sonuclar = hepsini_calistir(deneyi_calistir, deney_listesi())
    json_yaz("sonuclar.json", {
        "k_degerleri": K_DEGERLERI,
        "blok": blok_sayilari(),
        "deneyler": sonuclar,
    })


if __name__ == "__main__":
    main()
