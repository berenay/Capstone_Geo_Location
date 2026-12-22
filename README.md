# AGÜ GeoLocation Guesser

Fotoğraf yükleyip yerel referans arşivindeki en benzer görüntüyü bulan ve ilk tahminin koordinatını AGÜ Sümer Kampüsü haritasında gösteren Python prototipi.

## Kurulum (Windows PowerShell)

Proje kökünde:

~~~powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

## Uygulamayı açma

Önce referans görsellerini ve Excel dosyasını yerel proje kopyasına yerleştirin:

~~~text
raw_images/
├── metadata.xlsx
├── referans_01.jpeg
└── referans_02.jpeg
~~~

Excel sayfasında filename, lat, lon ve location_name sütunları gereklidir. Koordinatlar ondalık derece veya 1.000.000 ile ölçeklenmiş sayı olabilir. Test görsellerini ayrı tutun; raw_images içindeki Excel yalnızca referansları içermelidir.

Ardından uygulamayı başlatın:

~~~powershell
streamlit run app.py
~~~

Tarayıcıdaki arayüzden JPEG/PNG yükleyip “Konumu tahmin et” düğmesini seçin. Varsayılan olarak CLIP ilk 10 adayı getirir; SuperPoint + LightGlue yerel noktaları eşleştirir ve RANSAC geometrik tutarlılığa göre adayları yeniden sıralar. Harita ilk sıradaki koordinatı gösterir. Daire işareti koordinatı görsel olarak vurgular; proposal’daki adaptif güven yarıçapı değildir.

CLI baseline’ı kullanmak için:

~~~powershell
python .\kodlar\Capstione_01.py --validate-data
python .\kodlar\Capstione_01.py "C:\tam\yol\sorgu.jpeg"
python .\kodlar\Capstione_01.py "C:\tam\yol\sorgu.jpeg" --geometric-rerank --candidate-k 10 --top-k 3
~~~

İlk tahminde CLIP ve SuperPoint/LightGlue modelleri Hugging Face üzerinden indirilir. İnternet bağlantısı ve yeterli disk alanı gerekir. Modeller bellekte önbelleğe alınır; referans özellikleri de dosya değişmediği sürece yeniden hesaplanmaz.

## Mevcut sınırlar

- CLIP cosine skoru olasılık veya kalibre edilmiş güven değildir. RANSAC iç-örnek sayısı da tek başına güven değeri değildir.
- Geometrik yeniden sıralama yalnızca CLIP'in ilk K adayı içinde çalışır; doğru fotoğraf ilk K'ya alınmadıysa onu bulamaz.
- Şu an koordinat ilk sıradaki referanstan alınır. Proposal’daki ağırlıklı koordinat interpolasyonu, adaptif yarıçap ve beş backbone karşılaştırması henüz uygulanmamıştır.
- Gece/gündüz, bakış açısı ve örtüşme farkı yerel eşleşmeyi bozabilir. Her testte CLIP sırası ile yeniden sıralama sonucu ayrı kaydedilip ölçülmelidir.
- Test koordinatları tahmin sırasında kullanılmamalı; ayrı bir değerlendirme dosyasında saklanıp tahmin tamamlandıktan sonra ölçüm için okunmalıdır.
- Harita sınırı OpenStreetMap way 868658364 verisidir; resmî mülkiyet sınırı olarak değerlendirilmemelidir. Harita ve çizgi için © OpenStreetMap contributors (ODbL) atfı gösterilir.
- raw_images/ ve test_images/ .gitignore ile Git dışında tutulur. Fotoğraf ve metadata dosyaları depoya eklenmemelidir.

