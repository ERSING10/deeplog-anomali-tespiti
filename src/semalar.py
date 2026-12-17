# Rapordaki iki şemayı çizer: yöntemin akışı ve ağların katmanları.
import matplotlib.pyplot as plt

from grafikler import RENK, kaydet

GRI = ("#f3f5f8", "#8a94a3")        # (dolgu rengi, kenar rengi)
MAVI = ("#dfeaf8", RENK["LSTM"])
TURUNCU = ("#fbe6dd", RENK["MLP"])


def bos_tuval(figsize, yukseklik):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 100), ylim=(0, yukseklik))
    ax.axis("off")
    return fig, ax


def kutu(ax, x, y, genislik, yukseklik, yazi, dolgu=GRI[0], kenar=GRI[1]):
    ax.add_patch(plt.Rectangle((x, y), genislik, yukseklik, fc=dolgu, ec=kenar, lw=0.8))
    orta_x = x + genislik / 2
    orta_y = y + yukseklik / 2
    ax.text(orta_x, orta_y, yazi, ha="center", va="center", fontsize=8, linespacing=1.25)


def ok(ax, x1, y1, x2, y2):
    bicim = {"arrowstyle": "-|>", "lw": 0.9, "color": "#444444",
             "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8}
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=bicim)


# Şekil 1: log dizisinden blok kararına giden yol
def yontem_semasi():
    fig, ax = bos_tuval(figsize=(3.45, 2.75), yukseklik=80)

    ornek_dizi = "5  5  5  22  11  9  11  9  11  9  26  26  26  ..."
    kutu(ax, 3, 65, 94, 12, "Bir bloğun log anahtarı dizisi\n" + ornek_dizi)
    ok(ax, 27, 65, 27, 58)
    ok(ax, 76, 65, 76, 58)
    kutu(ax, 3, 45, 48, 13, "Girdi: önceki h = 10 anahtar\n5 5 5 22 11 9 11 9 11 9")
    kutu(ax, 58, 45, 39, 13, "Gerçek sonraki\nanahtar: 26")
    ok(ax, 27, 45, 27, 39)
    kutu(ax, 3, 27, 48, 12, "LSTM veya MLP\n+ softmax", *MAVI)
    ok(ax, 27, 27, 27, 21)
    kutu(ax, 3, 8, 48, 13, "En olası k anahtar\n{26, 11, 9, ...}")
    ok(ax, 51, 14.5, 58, 14.5)
    ok(ax, 77.5, 45, 77.5, 24)
    karar = "Gerçek anahtar ilk k\niçinde mi?\nHayır: blok anomali"
    kutu(ax, 58, 5, 39, 19, karar, *TURUNCU)
    kaydet(fig, "yontem")


# Şekil 2: iki ağın katmanları (h=10)
def ag_semasi():
    fig, ax = bos_tuval(figsize=(3.45, 2.95), yukseklik=86)

    ax.text(24, 82, "LSTM", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(76, 82, "MLP", ha="center", va="center", fontsize=9, fontweight="bold")
    # LSTM: zaman adımlarına açılmış iki katman
    for x, yazi in ((2, "$m_{t-10}$"), (17.5, "$m_{t-9}$"), (36, "$m_{t-1}$")):
        kutu(ax, x, 3, 12, 9, yazi)
        ok(ax, x + 6, 12, x + 6, 20)
        kutu(ax, x, 20, 12, 10, "64", *MAVI)
        ok(ax, x + 6, 30, x + 6, 37)
        kutu(ax, x, 37, 12, 10, "64", *MAVI)
    for y in (25, 42):
        ok(ax, 14, y, 17.5, y)
        ax.text(32.75, y, "...", ha="center", va="center", fontsize=9)
    ax.text(32.75, 7.5, "...", ha="center", va="center", fontsize=9)
    ok(ax, 42, 47, 42, 55)
    kutu(ax, 2, 55, 46, 9, "Doğrusal katman: 30 puan")
    ok(ax, 25, 64, 25, 69)
    kutu(ax, 2, 69, 46, 8, "Softmax: 30 olasılık")
    # MLP: pencerenin tamamı tek vektör
    kutu(ax, 54, 3, 44, 9, "Tek vektör: 10 × 30 = 300 girdi")
    ok(ax, 76, 12, 76, 20)
    kutu(ax, 54, 20, 44, 10, "128 nöron + ReLU", *TURUNCU)
    ok(ax, 76, 30, 76, 37)
    kutu(ax, 54, 37, 44, 10, "128 nöron + ReLU", *TURUNCU)
    ok(ax, 76, 47, 76, 55)
    kutu(ax, 54, 55, 44, 9, "Doğrusal katman: 30 puan")
    ok(ax, 76, 64, 76, 69)
    kutu(ax, 54, 69, 44, 8, "Softmax: 30 olasılık")
    kaydet(fig, "aglar")


if __name__ == "__main__":
    yontem_semasi()
    ag_semasi()
