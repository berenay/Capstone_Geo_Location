# Capstone Geo Location

Bu depo, proje raporundaki görsel tabanlı konum tahmini yaklaşımının Python prototipini içerir. İlk baseline, sorgu görselini referans görsellerle CLIP özellikleri ve cosine benzerliği üzerinden sıralar.

## Depo yapısı

~~~text
.
├── kodlar/
│   └── Capstione_01.py
├── src/
│   └── data/
│       ├── image_loader.py
│       └── metadata_loader.py
├── requirements.txt
└── README.md
~~~

## Veri

Görseller ve konum metaverisi bu depoya eklenmez. Kendi yerel kopyanızda aşağıdaki yapıyı oluşturun:

~~~text
raw_images/
├── metadata.xlsx
├── referans_01.jpeg
└── referans_02.jpeg
~~~

Excel dosyasında şu sütunlar bulunmalıdır: filename, lat, lon ve location_name. Koordinatlar ondalık derece veya 1.000.000 ile ölçeklenmiş sayı olarak girilebilir. metadata.xlsx dosyasındaki her referans adı aynı klasördeki bir JPEG/PNG dosyasına karşılık gelmelidir. Ham ve test görsellerinin Git'e eklenmesini önlemek için raw_images/ ve test_images/ yok sayılır.

## Kurulum (Windows PowerShell)

Proje kökünde:

~~~powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

PyTorch'un CUDA/GPU sürümü gerekiyorsa requirements kurulmadan önce PyTorch'un resmi kurulum seçicisinden uygun komutu kullanın.

## Çalıştırma

Önce Excel kayıtlarını ve referans görsellerini model indirmeden doğrulayın:

~~~powershell
python .\kodlar\Capstione_01.py --validate-data
~~~

Bir sorgu görselini eşleştirin:

~~~powershell
python .\kodlar\Capstione_01.py "C:\tam\yol\sorgu.jpeg"
~~~

Sorgu yolu verilmezse program yol ister. Aday sayısını değiştirmek için --top-k 5 kullanın. İlk çalıştırmada openai/clip-vit-large-patch14 modeli Hugging Face üzerinden indirilir; internet bağlantısı ve yeterli disk alanı gerekir. CPU'da çalışır, ancak model büyük olduğu için çıkarım yavaş olabilir.

## Baseline sınırları

- Koordinat tahmini ilk sıradaki referansın koordinatını kullanır.
- Cosine benzerliği olasılık veya kalibre edilmiş güven skoru değildir.
- Bu sürüm geometrik doğrulama, koordinat yeniden sıralama, harita veya kullanıcı arayüzü içermez.
- Başlangıç veri kümesi prototip içindir; güvenilir başarı ölçümü için daha geniş referans kümesi ve koordinatları bilinen ayrı test görselleri gerekir.
