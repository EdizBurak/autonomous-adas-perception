# Monoküler ADAS Algılama ve Takip Sistemi

<img width="1919" height="1079" alt="demo" src="https://github.com/user-attachments/assets/28ccdc08-b43a-4e34-a44c-73d9bd1be1ba" />

Tek bir ön kamera videosundan araç ve yaya algılayan, mesafe kestiren ve sürücüye uyarı üreten sürücü destek (ADAS) yazılımı. LiDAR veya radar kullanmaz. Python, OpenCV ve YOLOv8 ile geliştirilmiştir.

## Özellikler

- **Nesne takibi:** YOLOv8n ve ByteTrack ile araç, yaya, bisiklet, motosiklet, trafik ışığı ve DUR tabelası
- **Mesafe kestirimi:** Pinhole kamera modeli ve 1D Kalman filtresi
- **Öndeki araç uyarısı:** Takip mesafesi 11 metrenin altına inince görsel uyarı
- **Yan şerit uyarısı:** Yan şeritteki araçları 35 metreye kadar izler, 8 metrenin altında kritik uyarı verir (ekranda `BSD` etiketi)
- **Kaput filtresi:** Araç kaputu ve cam yansımasından gelen hatalı algılamaları eler
- **Gösterge ekranı:** FPS, takip edilen nesne sayısı ve 100 metrelik kuşbakışı radar
- **Şerit analizi (geliştirme aşamasında):** HLS eşikleme, kuşbakışı dönüşüm (BEV), kayan pencereler ve 2. derece polinom

## Performans

Demo videosunda (1920x1080, 54 saniye, CPU) ortalama **15 FPS**. Nesne algılama iki karede bir çalışır: algılama yapılan karelerde yaklaşık 12, diğerlerinde yaklaşık 21 FPS.

## Nasıl çalışır?

```mermaid
flowchart LR
    A[Video karesi] --> B[Şerit analizi]
    A --> C[YOLOv8 + ByteTrack]
    C --> D[Mesafe + Kalman]
    D --> E[Uyarı kararları]
    B --> F[Gösterge ekranı]
    E --> F
```

Mesafe formülü: `d = (H × f) / Δy`

`H` kamera yüksekliği, `f` piksel cinsinden odak uzaklığı, `Δy` nesnenin alt kenarı ile ufuk çizgisi arasındaki farktır.

## Kurulum

```bash
git clone https://github.com/EdizBurak/autonomous-adas-perception.git
cd autonomous-adas-perception
pip install -r requirements.txt
```

## Kullanım

1. Yol videonu `video.mp4` adıyla proje klasörüne koy.
2. Programı çalıştır:

```bash
python calistir.py
```

Çıkmak için `q` tuşuna bas. Sonuç `adas_demo_kaydi.mp4` olarak kaydedilir. YOLOv8 modeli ilk çalıştırmada otomatik iner. CUDA destekli ekran kartı varsa kullanılır, yoksa CPU ile çalışır.

## Sınırlamalar

- Kamera yüksekliği, odak uzaklığı ve ufuk çizgisi sabit varsayılır. Farklı bir kamerada ayarlanmaları gerekir.
- Şerit analizi demo videosunda güvenilir sonuç vermiyor, eşik ve perspektif ayarları geliştirilecek.
- Mesafe kestirimi düz yol varsayar, yokuşta hata artar.
- Yan şerit uyarısı yalnızca ön kameranın gördüğü alanı kapsar.
- Sistem algılama ve uyarı yapar, aracı kontrol etmez. Gerçek sürüşte kullanılmak üzere tasarlanmamıştır.

## Geliştirici

**Ediz Burak Akıncı**, Elektrik-Elektronik Mühendisliği, Kırıkkale Üniversitesi

[LinkedIn](https://www.linkedin.com/in/edizburakakinci)
