# Karşılaştırılan iki ağ: LSTM ve MLP
import torch
import torch.nn as nn
import torch.nn.functional as F

from veri import SINIF_SAYISI, SONUC_KLASORU


# Olayları sırayla okur ve hafızasında bilgi taşır (makaledeki yapı).
class LSTMModel(nn.Module):
    def __init__(self, h):      # h yalnızca MLP'ye gerekir
        super().__init__()
        self.lstm = nn.LSTM(SINIF_SAYISI, 64, num_layers=2, batch_first=True)
        self.cikis = nn.Linear(64, SINIF_SAYISI)

    def forward(self, pencereler):
        girdi = F.one_hot(pencereler, SINIF_SAYISI).float()
        tum_adimlar, _ = self.lstm(girdi)
        son_adim = tum_adimlar[:, -1]
        return self.cikis(son_adim)


# Penceredeki h olayı tek uzun vektör yapar ve hepsini aynı anda görür.
class MLPModel(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.ag = nn.Sequential(
            nn.Linear(h * SINIF_SAYISI, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, SINIF_SAYISI),
        )

    def forward(self, pencereler):
        girdi = F.one_hot(pencereler, SINIF_SAYISI).float()
        tek_vektor = girdi.flatten(1)
        return self.ag(tek_vektor)


MODELLER = {"LSTM": LSTMModel, "MLP": MLPModel}


# Tohum sabit olduğu için model her çalıştırmada aynı ağırlıklarla başlar.
def model_kur(model_adi, h, tohum):
    torch.manual_seed(tohum)
    return MODELLER[model_adi](h)


def model_yolu(model_adi, tohum):
    return SONUC_KLASORU / "modeller" / f"son_{model_adi}_tohum{tohum}.pt"


def modeli_kaydet(model, model_adi, h, tohum, k):
    kayit = {"agirlik": model.state_dict(), "k": k, "h": h}
    torch.save(kayit, model_yolu(model_adi, tohum))


# Eğitilmiş modeli ve onun için seçilen k değerini döndürür.
def modeli_yukle(model_adi, tohum):
    kayit = torch.load(model_yolu(model_adi, tohum))
    model = MODELLER[model_adi](kayit["h"])
    model.load_state_dict(kayit["agirlik"])
    return model, kayit["k"]
