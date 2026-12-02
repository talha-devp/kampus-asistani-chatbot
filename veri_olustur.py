"""
Kampüs Asistanı veri setini oluşturur -> data/kampus_verisi.xlsx

Yapı, hocanın paylaştığı harry_potter_data_02.xlsx ile aynıdır:
  - 'content' sütunu : soru YA DA bilgi cümlesi
  - 'answer'  sütunu : soru ise cevabı, bilgi cümlesi ise boş

Ek olarak 'smalltalk' sayfasında selamlama / "sen kimsin" gibi
sohbet soruları ve cevapları bulunur.

Not: "Kuzey Ufuk Üniversitesi" kurgusal bir üniversitedir; tüm
bilgiler örnek amaçlı uydurulmuştur.

Çalıştırma:  python veri_olustur.py
"""
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# 1) SORU & CEVAP İKİLİLERİ  (birinci FAISS indeksi bunlardan kurulur)
# ---------------------------------------------------------------------------
QA_PAIRS = [
    ("Ders kaydı ne zaman yapılır?",
     "Güz dönemi ders kayıtları 14-18 Eylül 2026 tarihleri arasında Öğrenci Bilgi Sistemi (ÖBS) üzerinden yapılır."),
    ("Ders kaydını nereden yapabilirim?",
     "Ders kaydı, obs.kuzeyufuk.edu.tr adresindeki Öğrenci Bilgi Sistemi (ÖBS) üzerinden yapılır."),
    ("Ekle-bırak dönemi ne zaman?",
     "Ekle-bırak dönemi, derslerin başladığı ilk haftadır (21-25 Eylül 2026)."),
    ("Dersler ne zaman başlıyor?",
     "Güz dönemi dersleri 21 Eylül 2026 Pazartesi günü başlar."),
    ("Vize sınavları ne zaman?",
     "Vize (ara) sınavları 9-20 Kasım 2026 tarihleri arasında yapılır."),
    ("Final sınavları ne zaman?",
     "Final sınavları 4-15 Ocak 2027 tarihleri arasında yapılır."),
    ("Bütünleme sınavları ne zaman yapılır?",
     "Bütünleme sınavları 25-29 Ocak 2027 tarihleri arasında yapılır."),
    ("Bir dönemde en fazla kaç AKTS alabilirim?",
     "Normal yük 30 AKTS'dir; genel not ortalaması (GANO) 3.00 ve üzeri olan öğrenciler en fazla 42 AKTS alabilir."),
    ("Devamsızlık sınırı nedir?",
     "Teorik derslerde devamsızlık sınırı %30, uygulamalı ve laboratuvar derslerinde %20'dir."),
    ("Not ortalaması nasıl hesaplanır?",
     "Ortalama, her dersin harf notu katsayısı ile AKTS'sinin çarpımlarının toplamının toplam AKTS'ye bölünmesiyle hesaplanır."),
    ("Dersten geçmek için kaç almam gerekiyor?",
     "Bir dersten başarılı sayılmak için en az DD harf notu almak ve dönem sonu genel not ortalamasının (GANO) 2.00'ın altına düşmemesi gerekir."),
    ("Vize ve finalin not ortalamasına etkisi nedir?",
     "Başarı notunun %40'ı vize sınavından, %60'ı final sınavından gelir."),
    ("Mazeret sınavına nasıl başvurabilirim?",
     "Mazeret sınavı için sınavdan sonraki 5 iş günü içinde sağlık raporu veya resmi belge ile fakülte sekreterliğine dilekçe verilir."),
    ("Çift anadal yapmak için şartlar nelerdir?",
     "Çift anadal için en az 3. dönemde olmak ve genel not ortalamasının (GANO) 3.00 veya üzeri olması gerekir."),
    ("Yan dal programına kimler başvurabilir?",
     "Yan dal programına genel not ortalaması (GANO) en az 2.50 olan ve 3. ile 6. dönemler arasındaki öğrenciler başvurabilir."),
    ("Erasmus başvuru şartları nelerdir?",
     "Erasmus için genel not ortalamasının (GANO) en az 2.20 olması ve üniversitenin yabancı dil sınavından en az 60 puan alınması gerekir."),
    ("Zorunlu staj ne kadar sürüyor?",
     "Mühendislik bölümlerinde zorunlu staj toplam 40 iş günüdür ve iki ayrı yaz döneminde 20'şer iş günü olarak yapılır."),
    ("Başarı bursu nasıl veriliyor?",
     "Her bölümde dönem sonunda GANO sıralamasında ilk %5'e giren öğrenciler bir sonraki dönem için %50 başarı bursu alır."),
    ("Harç ücretini taksitle ödeyebilir miyim?",
     "Evet, öğrenim ücreti kredi kartına 9 taksite kadar ya da banka havalesiyle dönem başı ve dönem ortası olmak üzere 2 taksitte ödenebilir."),
    ("Kütüphane saat kaçta açılıyor?",
     "Merkez Kütüphane hafta içi 08:00-23:00, hafta sonu 10:00-20:00 saatleri arasında açıktır; final haftalarında 7/24 hizmet verir."),
    ("Kütüphaneden kaç kitap alabilirim?",
     "Lisans öğrencileri aynı anda en fazla 5 kitabı 15 gün süreyle ödünç alabilir."),
    ("Kitabı geç iade edersem ne olur?",
     "Geç iade edilen her kitap için günlük 3 TL gecikme cezası uygulanır."),
    ("Yemekhane saatleri nedir?",
     "Merkez yemekhane öğle yemeği için 11:30-14:00, akşam yemeği için 17:00-19:00 saatleri arasında açıktır."),
    ("Yemekhanede bir öğün ne kadar?",
     "Öğrenciler için tabldot bir öğün 40 TL'dir ve öğrenci kartıyla ödenir."),
    ("Kampüse servis var mı?",
     "Evet, Ufuk metro istasyonu ile kampüs arasında ring servisi hafta içi 07:30-22:00 saatleri arasında her 20 dakikada bir çalışır."),
    ("Öğrenci kartımı kaybettim ne yapmalıyım?",
     "Kayıp öğrenci kartı için ÖBS üzerinden yeni kart talebi oluşturup 150 TL kart ücretini ödemeniz gerekir; yeni kart 3 iş günü içinde Öğrenci İşleri'nden teslim alınır."),
    ("Öğrenci belgesini nereden alabilirim?",
     "Öğrenci belgesi e-Devlet üzerinden veya ÖBS'den anında, ücretsiz ve e-imzalı olarak alınabilir."),
    ("Transkript nasıl alınır?",
     "Transkript ÖBS'den e-imzalı olarak indirilebilir; ıslak imzalı transkript için Öğrenci İşleri Daire Başkanlığı'na başvurulur."),
    ("Mezun olmak için kaç AKTS gerekir?",
     "Lisans programlarından mezun olmak için 240 AKTS'yi tamamlamak ve genel not ortalamasının (GANO) en az 2.00 olması gerekir."),
    ("Kaydımı dondurabilir miyim?",
     "Evet, haklı ve belgelenmiş bir mazeret varsa öğrenim süresi boyunca en fazla 2 dönem kayıt dondurulabilir."),
    ("Öğrenci İşleri kaçta açık?",
     "Öğrenci İşleri Daire Başkanlığı hafta içi 09:00-16:30 saatleri arasında hizmet verir."),
    ("Kampüste internet şifresi nedir?",
     "Kampüs kablosuz ağına 'KUU-Ogrenci' ağı üzerinden ÖBS kullanıcı adı ve şifrenizle bağlanabilirsiniz."),
    ("Yurt başvurusu nasıl yapılır?",
     "Üniversite yurdu başvuruları Ağustos ayında ÖBS üzerinden alınır; yerleştirme mesafe ve gelir durumuna göre yapılır."),
    ("Psikolojik danışmanlık hizmeti var mı?",
     "Evet, Psikolojik Danışma Merkezi öğrencilere ücretsiz ve gizli danışmanlık verir; randevu ÖBS üzerinden alınır."),
    ("Kampüste sağlık merkezi var mı?",
     "Evet, A Blok zemin kattaki Sağlık Merkezi hafta içi 08:30-17:30 saatleri arasında ücretsiz hizmet verir."),
    ("Okulun rektörü kim?",
     "Kuzey Ufuk Üniversitesi'nin rektörü Prof. Dr. Selin Aydemir'dir."),
    ("Üniversitede hangi fakülteler var?",
     "Üniversitede Mühendislik ve Doğa Bilimleri, İktisadi ve İdari Bilimler, Hukuk, İletişim ve Sağlık Bilimleri olmak üzere 5 fakülte vardır."),
    ("Spor salonunu kullanmak ücretli mi?",
     "Hayır, Spor Merkezi öğrenciler için ücretsizdir; öğrenci kartı ile giriş yapılır."),
    ("Hazırlık sınıfını nasıl geçebilirim?",
     "Hazırlık sınıfını geçmek için yılsonu yeterlik sınavından en az 60 almak veya geçerli bir YDS/TOEFL/IELTS puanı sunmak gerekir."),
    ("Danışman hocamı nasıl öğrenirim?",
     "Akademik danışmanınızın adını ve iletişim bilgilerini ÖBS'deki 'Danışman Bilgileri' ekranından görebilirsiniz."),
]

# ---------------------------------------------------------------------------
# 2) BİLGİ CÜMLELERİ  (ikinci FAISS indeksi bunlar + Q&A'lardan kurulur)
# ---------------------------------------------------------------------------
FACTS = [
    # Genel
    "Kuzey Ufuk Üniversitesi 1998 yılında kurulmuş bir vakıf üniversitesidir.",
    "Kuzey Ufuk Üniversitesi'nin kısaltması KUÜ'dür.",
    "Üniversitenin ana yerleşkesi İstanbul'da, Ufuk Vadisi'nde bulunur.",
    "Üniversitenin rektörü Prof. Dr. Selin Aydemir'dir.",
    "Üniversitede 5 fakülte, 2 meslek yüksekokulu ve 1 yabancı diller okulu vardır.",
    "Mühendislik ve Doğa Bilimleri Fakültesi'nin dekanı Prof. Dr. Kemal Ersoy'dur.",
    "Hukuk Fakültesi'nin dekanı Prof. Dr. Ayşe Tunalı'dır.",
    "Üniversitede yaklaşık 14.000 öğrenci öğrenim görmektedir.",
    "Eğitim dili İngilizce olan programlarda bir yıllık hazırlık sınıfı zorunludur.",
    "Türkçe programlarda hazırlık sınıfı isteğe bağlıdır.",
    "Üniversitenin resmi web sitesi www.kuzeyufuk.edu.tr adresidir.",
    # Akademik takvim
    "2026-2027 güz dönemi dersleri 21 Eylül 2026'da başlar.",
    "Güz dönemi ders kayıtları 14-18 Eylül 2026 tarihleri arasındadır.",
    "Ekle-bırak haftası 21-25 Eylül 2026 tarihleri arasındadır.",
    "Güz dönemi vize sınavları 9-20 Kasım 2026 tarihleri arasında yapılır.",
    "Güz dönemi son ders günü 1 Ocak 2027'dir.",
    "Güz dönemi final sınavları 4-15 Ocak 2027 tarihleri arasındadır.",
    "Bütünleme sınavları 25-29 Ocak 2027 tarihleri arasında yapılır.",
    "Bahar dönemi dersleri 15 Şubat 2027'de başlar.",
    "Yaz okulu Temmuz ve Ağustos aylarında 7 hafta sürer.",
    "29 Ekim Cumhuriyet Bayramı'nda üniversitede ders yapılmaz.",
    # Kayıt ve ders seçimi
    "Ders kayıtları Öğrenci Bilgi Sistemi (ÖBS) üzerinden yapılır.",
    "ÖBS'nin adresi obs.kuzeyufuk.edu.tr'dir.",
    "Ders kaydının tamamlanması için akademik danışmanın onayı gerekir.",
    "Danışman onayı verilmeyen ders kayıtları geçersiz sayılır.",
    "Öğrenim ücretini ödemeyen öğrenciler ders kaydı yapamaz.",
    "Bir dönemde normal ders yükü 30 AKTS'dir.",
    "Genel not ortalaması (GANO) 3.00 ve üzeri olan öğrenciler dönemde en fazla 42 AKTS alabilir.",
    "Genel not ortalaması (GANO) 2.00'ın altında olan öğrenciler en fazla 30 AKTS alabilir ve önce başarısız derslerini almak zorundadır.",
    "Ekle-bırak haftasında ders eklenebilir veya bırakılabilir.",
    "Ekle-bırak haftasından sonra bırakılan dersler transkriptte W notu ile görünür.",
    "Dersten çekilme (W) son tarihi dönemin 10. haftasıdır.",
    "Seçmeli dersler için kontenjanlar ÖBS'de ilan edilir.",
    # Not sistemi
    "Harf notu katsayıları şöyledir: AA 4.00, BA 3.50, BB 3.00, CB 2.50, CC 2.00, DC 1.50, DD 1.00, FD 0.50, FF 0.00.",
    "FF ve FD notları başarısız notlardır.",
    "DD ve DC notları koşullu geçer notlardır.",
    "Koşullu geçer notla geçilen dersler GANO 2.00'ın altındaysa tekrar alınmalıdır.",
    "Devamsızlık nedeniyle başarısız olan öğrenciye NA notu verilir ve NA notu FF ile eşdeğerdir.",
    "Başarı notunun %40'ı vize, %60'ı final sınavından oluşur.",
    "Bazı derslerde ödev ve proje notları vize notunun bir kısmını oluşturabilir.",
    "Finalde 100 üzerinden en az 40 alamayan öğrenci dersten başarısız sayılır.",
    "Dönem not ortalamasına DNO, genel not ortalamasına GANO denir.",
    "Genel not ortalaması (GANO) 3.00-3.49 arasında olan öğrenciler onur öğrencisi sayılır.",
    "Genel not ortalaması (GANO) 3.50 ve üzeri olan öğrenciler yüksek onur öğrencisi sayılır.",
    "Tekrar alınan derslerde son alınan not geçerlidir.",
    "Sınav sonuçları sınavdan sonraki 7 gün içinde ÖBS'de ilan edilir.",
    "Sınav sonucuna itiraz, sonuçların ilanından itibaren 5 iş günü içinde dilekçe ile yapılır.",
    # Sınavlar
    "Vize sınavına mazereti nedeniyle giremeyen öğrenciler mazeret sınavına girebilir.",
    "Final ve bütünleme sınavları için mazeret sınavı yapılmaz.",
    "Mazeret başvurusu sınavdan sonraki 5 iş günü içinde fakülte sekreterliğine yapılır.",
    "Mazeret sınavları final haftasından önceki hafta yapılır.",
    "Bütünleme sınavına finalde başarısız olan veya finale girmeyen öğrenciler girebilir.",
    "Bütünleme sınavı notu final notunun yerine geçer.",
    "Mezuniyetine tek dersi kalan öğrenciler tek ders sınavına girebilir.",
    "Sınavlara öğrenci kartı veya kimlik kartı ile girilir.",
    "Sınavda kopya çeken öğrenci hakkında disiplin soruşturması açılır.",
    # Devam
    "Teorik derslerde devam zorunluluğu %70'tir.",
    "Uygulamalı ve laboratuvar derslerinde devam zorunluluğu %80'dir.",
    "Yoklamalar derslerde akıllı kart okuyucu veya QR kod ile alınır.",
    # Çift anadal / yan dal / yatay geçiş
    "Çift anadal başvuruları her güz döneminin başında alınır.",
    "Çift anadal için genel not ortalamasının (GANO) en az 3.00 olması gerekir.",
    "Çift anadal öğrencisi ikinci programdan ek ücret ödemez.",
    "Yan dal programına başvuru için genel not ortalamasının (GANO) en az 2.50 olması gerekir.",
    "Yan dal programını tamamlayan öğrenciye yan dal sertifikası verilir.",
    "Kurum içi yatay geçiş başvuruları Temmuz ayında alınır.",
    "Yatay geçişte GANO şartı en az 2.50'dir.",
    # Uluslararası
    "Erasmus+ programı ile öğrenciler 1 veya 2 dönem yurt dışında okuyabilir.",
    "Erasmus başvuruları her yıl Şubat ayında Uluslararası Ofis'e yapılır.",
    "Erasmus için genel not ortalamasının (GANO) en az 2.20 olması gerekir.",
    "Erasmus için üniversitenin yabancı dil sınavından en az 60 puan alınması gerekir.",
    "Erasmus öğrencilerine Avrupa Birliği tarafından aylık hibe ödenir.",
    "Uluslararası Ofis B Blok 2. katta bulunur.",
    # Staj
    "Mühendislik bölümlerinde zorunlu staj toplam 40 iş günüdür.",
    "Stajlar genellikle 2. ve 3. sınıftan sonraki yaz dönemlerinde yapılır.",
    "Staj sigortası üniversite tarafından yapılır.",
    "Staj başvuru formu stajdan en az 3 hafta önce bölüm staj komisyonuna teslim edilmelidir.",
    "Staj defteri staj bitiminden sonraki 15 gün içinde teslim edilir.",
    # Burs ve ücretler
    "Üniversitede tam burs, %50 burs ve %25 burs olmak üzere üç tür burs vardır.",
    "Dönem sonunda bölümünde ilk %5'e giren öğrenciler bir sonraki dönem %50 başarı bursu alır.",
    "Burslu öğrencinin bursunun devamı için GANO'sunun en az 2.50 olması gerekir.",
    "Spor ve sanat alanında başarılı öğrencilere özel burs verilebilir.",
    "2026-2027 akademik yılı lisans öğrenim ücreti yıllık 420.000 TL'dir.",
    "Öğrenim ücreti kredi kartına 9 taksite kadar ödenebilir.",
    "Peşin ödemelerde öğrenim ücretine %8 indirim uygulanır.",
    "Kardeşi aynı üniversitede okuyan öğrencilere %10 kardeş indirimi yapılır.",
    # Kütüphane
    "Merkez Kütüphane hafta içi 08:00-23:00 saatleri arasında açıktır.",
    "Merkez Kütüphane hafta sonu 10:00-20:00 saatleri arasında açıktır.",
    "Final haftalarında kütüphane 7/24 açıktır.",
    "Lisans öğrencileri aynı anda en fazla 5 kitap ödünç alabilir.",
    "Kitap ödünç alma süresi 15 gündür ve iki kez uzatılabilir.",
    "Geç iade edilen kitaplar için günlük 3 TL gecikme cezası uygulanır.",
    "Kütüphanede grup çalışma odaları ÖBS üzerinden 2 saatliğine rezerve edilebilir.",
    "Kütüphanenin elektronik veri tabanlarına kampüs dışından VPN ile erişilebilir.",
    # Kampüs yaşamı
    "Merkez yemekhane öğle yemeği için 11:30-14:00 saatleri arasında açıktır.",
    "Merkez yemekhane akşam yemeği için 17:00-19:00 saatleri arasında açıktır.",
    "Yemekhanede öğrenciler için tabldot fiyatı 40 TL'dir.",
    "Yemekhanede vejetaryen menü seçeneği her gün bulunur.",
    "Kampüste 3 kafeterya ve 1 kahve dükkânı vardır.",
    "Ring servisi Ufuk metro istasyonu ile kampüs arasında çalışır.",
    "Ring servisi hafta içi 07:30-22:00 saatleri arasında 20 dakikada bir kalkar.",
    "Ring servisi öğrenciler için ücretsizdir.",
    "Kampüste öğrenci otoparkı ücretsizdir ancak araç kaydı gerekir.",
    "Üniversitenin 600 kişilik kız ve 400 kişilik erkek yurdu vardır.",
    "Yurt başvuruları her yıl Ağustos ayında ÖBS üzerinden alınır.",
    "Yurt ücreti aylık 9.500 TL'dir ve kahvaltı ile akşam yemeği dahildir.",
    "Spor Merkezi'nde kapalı yüzme havuzu, fitness salonu ve basketbol sahası bulunur.",
    "Spor Merkezi öğrenciler için ücretsizdir.",
    "Spor Merkezi hafta içi 07:00-22:00 saatleri arasında açıktır.",
    "Üniversitede 45'ten fazla öğrenci kulübü vardır.",
    "Kulüp tanıtım günleri her yıl Ekim ayının ilk haftasında yapılır.",
    "Yeni bir öğrenci kulübü kurmak için en az 20 öğrencinin imzası gerekir.",
    "Bahar şenliği her yıl Mayıs ayında yapılır.",
    # Hizmetler
    "Öğrenci İşleri Daire Başkanlığı A Blok giriş katındadır.",
    "Öğrenci İşleri hafta içi 09:00-16:30 saatleri arasında açıktır.",
    "Öğrenci belgesi e-Devlet ve ÖBS üzerinden ücretsiz alınabilir.",
    "Transkript ÖBS üzerinden e-imzalı olarak indirilebilir.",
    "Kayıp öğrenci kartı yenileme ücreti 150 TL'dir.",
    "Yeni öğrenci kartı 3 iş günü içinde hazırlanır.",
    "Öğrenci kartı yemekhane, kütüphane ve turnike girişlerinde kullanılır.",
    "Sağlık Merkezi A Blok zemin katta bulunur.",
    "Sağlık Merkezi hafta içi 08:30-17:30 saatleri arasında açıktır.",
    "Psikolojik Danışma Merkezi öğrencilere ücretsiz ve gizli danışmanlık hizmeti verir.",
    "Engelli Öğrenci Birimi sınavlarda ek süre ve erişilebilirlik desteği sağlar.",
    "Kariyer Merkezi her bahar döneminde kariyer fuarı düzenler.",
    "Kariyer Merkezi CV hazırlama ve mülakat atölyeleri düzenler.",
    "Kampüs kablosuz ağının adı KUU-Ogrenci'dir.",
    "Kablosuz ağa ÖBS kullanıcı adı ve şifresiyle bağlanılır.",
    "Her öğrenciye @ogr.kuzeyufuk.edu.tr uzantılı bir e-posta adresi verilir.",
    "Ders materyalleri Ufuk Online adlı öğrenme yönetim sisteminde paylaşılır.",
    "ÖBS şifresini unutan öğrenciler giriş ekranındaki 'Şifremi Unuttum' bağlantısını kullanabilir.",
    # Kayıt dondurma / mezuniyet
    "Haklı ve belgelenmiş mazereti olan öğrenciler en fazla 2 dönem kayıt dondurabilir.",
    "Kayıt dondurma başvurusu dönemin ilk 4 haftası içinde yapılmalıdır.",
    "Lisans programlarından mezuniyet için 240 AKTS gereklidir.",
    "Mezuniyet için genel not ortalamasının (GANO) en az 2.00 olması gerekir.",
    "Lisans programları için azami öğrenim süresi 7 yıldır.",
    "Mezuniyet töreni her yıl Haziran ayında yapılır.",
    "Diploma, mezuniyetten sonra yaklaşık 2 ay içinde Öğrenci İşleri'nden teslim alınır.",
    "Diploma tesliminde öğrenci kartının iade edilmesi gerekir.",
]

# ---------------------------------------------------------------------------
# 3) SOHBET (selamlama / bot hakkında) ÇİFTLERİ
# ---------------------------------------------------------------------------
SMALLTALK = [
    ("Merhaba", "Merhaba! Ben Kampüs Asistanı. Kuzey Ufuk Üniversitesi ile ilgili sorularınızı yanıtlayabilirim. Size nasıl yardımcı olabilirim?"),
    ("Selam", "Selam! Ben Kampüs Asistanı. Ders kaydı, sınavlar, burslar, kampüs hizmetleri gibi konularda sorabilirsiniz."),
    ("Günaydın", "Günaydın! Kampüsle ilgili ne öğrenmek istersiniz?"),
    ("İyi akşamlar", "İyi akşamlar! Size nasıl yardımcı olabilirim?"),
    ("Nasılsın?", "Teşekkür ederim, ben bir yazılımım ama gayet iyi çalışıyorum :) Size nasıl yardımcı olabilirim?"),
    ("Sen kimsin?", "Ben Kampüs Asistanı; Kuzey Ufuk Üniversitesi öğrencilerinin akademik ve kampüs hayatıyla ilgili sorularını yanıtlayan bir sohbet botuyum."),
    ("Ne işe yararsın?", "Ders kaydı, akademik takvim, sınavlar, not sistemi, burslar, kütüphane, yemekhane, ulaşım ve öğrenci hizmetleri hakkındaki sorularınızı yanıtlayabilirim."),
    ("Neler sorabilirim?", "Örneğin: 'Ders kaydı ne zaman?', 'Devamsızlık sınırı nedir?', 'Kütüphane kaçta kapanıyor?', 'Erasmus şartları neler?' gibi sorular sorabilirsiniz."),
    ("Teşekkürler", "Rica ederim! Başka bir sorunuz olursa buradayım."),
    ("Teşekkür ederim", "Ne demek, yardımcı olabildiysem ne mutlu! Başka sorunuz var mı?"),
    ("Görüşürüz", "Görüşmek üzere! Derslerinizde başarılar dilerim."),
    ("Hoşça kal", "Hoşça kalın! İhtiyacınız olursa tekrar yazabilirsiniz."),
]


def main() -> None:
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "kampus_verisi.xlsx"

    rows = [{"content": q, "answer": a} for q, a in QA_PAIRS]
    rows += [{"content": f, "answer": None} for f in FACTS]
    main_df = pd.DataFrame(rows, columns=["content", "answer"])
    small_df = pd.DataFrame(SMALLTALK, columns=["content", "answer"])

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        main_df.to_excel(writer, sheet_name="Sheet1", index=False)
        small_df.to_excel(writer, sheet_name="smalltalk", index=False)

    print(f"{out} oluşturuldu: {len(QA_PAIRS)} soru-cevap, {len(FACTS)} bilgi cümlesi, "
          f"{len(SMALLTALK)} sohbet çifti.")


if __name__ == "__main__":
    main()
