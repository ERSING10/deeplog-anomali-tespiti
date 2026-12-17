# Modeli yalnızca normal bloklarla eğitir.
import copy
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn.functional as F

EN_FAZLA_EPOCH = 100
SABIR = 10      # doğrulama kaybı bu kadar epoch iyileşmezse eğitim durur
AYNI_ANDA = 7   # aynı anda yürüyen eğitim sayısı


# Eğitim verisinin üzerinden bir kez geçer, ortalama eğitim kaybını döndürür.
def bir_epoch_egit(model, eniyileyici, X, y, batch_size):
    model.train()
    toplam_kayip = 0.0
    karisik_sira = torch.randperm(len(y))
    for secilenler in karisik_sira.split(batch_size):
        tahmin = model(X[secilenler])
        kayip = F.cross_entropy(tahmin, y[secilenler])

        eniyileyici.zero_grad()
        kayip.backward()        # her ağırlığın hataya katkısını bul
        eniyileyici.step()      # ağırlıkları düzelt

        toplam_kayip += kayip.item() * len(secilenler)
    return toplam_kayip / len(y)


@torch.no_grad()
def kayip_hesapla(model, X, y):
    model.eval()
    return F.cross_entropy(model(X), y).item()


# Doğrulama kaybı iyileşmeyi bırakınca durur, modeli en iyi epoch'taki hâline döndürür.
def erken_durdurarak_egit(model, egitim, dogrulama, learning_rate, batch_size):
    X_egitim, y_egitim = egitim
    X_dogrulama, y_dogrulama = dogrulama
    eniyileyici = torch.optim.Adam(model.parameters(), lr=learning_rate)

    en_dusuk_kayip = float("inf")
    en_iyi_agirliklar = None
    bekleme = 0
    gecmis = []
    for epoch in range(EN_FAZLA_EPOCH):
        egitim_kaybi = bir_epoch_egit(model, eniyileyici, X_egitim, y_egitim, batch_size)
        dogrulama_kaybi = kayip_hesapla(model, X_dogrulama, y_dogrulama)
        gecmis.append((egitim_kaybi, dogrulama_kaybi))

        if dogrulama_kaybi < en_dusuk_kayip:
            en_dusuk_kayip = dogrulama_kaybi
            en_iyi_agirliklar = copy.deepcopy(model.state_dict())
            bekleme = 0
        else:
            bekleme += 1
        if bekleme == SABIR:
            break

    model.load_state_dict(en_iyi_agirliklar)
    return gecmis


# Epoch sayısı önceden bellidir, doğrulama verisi kullanılmaz.
def sabit_epoch_egit(model, egitim, learning_rate, batch_size, epoch_sayisi):
    X, y = egitim
    eniyileyici = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epoch_sayisi):
        bir_epoch_egit(model, eniyileyici, X, y, batch_size)


def tek_cekirdek_kullan():
    torch.set_num_threads(1)


# Verilen fonksiyonu her deney için çalıştırır, sonuçları aynı sırayla döndürür.
def hepsini_calistir(fonksiyon, deneyler):
    sonuclar = []
    with ProcessPoolExecutor(AYNI_ANDA, initializer=tek_cekirdek_kullan) as havuz:
        for sonuc in havuz.map(fonksiyon, deneyler):
            sonuclar.append(sonuc)
            print(f"{len(sonuclar)}/{len(deneyler)} bitti", flush=True)
    return sonuclar
