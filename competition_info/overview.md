# 🏆 Datathon 2026

Datathon 2026 başlıyor! **Kurallar, tanım, değerlendirme ve kod** kısımlarını detaylı olarak incelemeyi unutmayın!

---

## 📝 Genel Bakış

**Datathon 2026 Ana Görev Dataset** içerisinde öğrencilerin akademik, teknik, proje, portfolyo, mülakat ve kariyer hazırlık süreçlerine ait veriler bulunmaktadır. Veri setinde öğrencilerin;
* Hedef kariyer rolleri,
* Teknik beceri skorları,
* Proje deneyimleri,
* Staj bilgileri,
* Portfolyo ve GitHub aktiviteleri,
* İletişim ve takım çalışması gibi sosyal becerileri yer almaktadır.

> [!IMPORTANT]
> **Train veri setinde** her öğrenci için `career_success_score` değeri verilmiştir. Bu skor, öğrencinin kariyer başarısını temsil eden **0-100** aralığında sürekli bir hedef değişkendir. Yarışmacılardan beklenen, **test veri setindeki** öğrenci profillerine göre her öğrencinin `career_success_score` değerini tahmin etmeleridir.

> [!NOTE]
> Veri setinde sayısal, kategorik ve doğal dil tabanlı alanlar birlikte bulunmaktadır. `mentor_feedback_text` alanı, öğrencinin gelişimi ve potansiyeli hakkında mentor perspektifinden yazılmış kısa bir değerlendirme metnidir. Bu nedenle yarışmacıların yalnızca klasik sayısal değişkenleri değil, **doğal dil alanından** gelen bilgiyi de modelleme sürecine dahil etmeleri beklenmektedir.

---

## 📂 Dosyalar

* 📄 `train.csv` - Training veri seti. Öğrenci bilgileri ve hedef değişken olan `career_success_score` alanını içerir.
* 📄 `test_x.csv` - Test veri seti. Tahmin edilmesi gereken öğrenci bilgilerini içerir. Bu dosyada `career_success_score` alanı bulunmaz. *(Not: Dizin içerisindeki dosya adı `test_x.csv`'dir.)*
* 📄 `sample_submission.csv` - Submit edilmesi gereken örnek dosya formatıdır.

---

## 📈 Değerlendirme (Evaluation)

Bu yarışma, her bir örnek verinin `career_success_score` değerini doğru bir şekilde tahmin etmeyi amaçlamaktadır. Yarışmanın başarısını ölçmek için kullanılacak metrik ise **MSE (Mean Squared Error - Ortalama Kare Hata)** olacaktır.

$$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$

> [!TIP]
> Ortalama kare sapma (MSE), bir yanda gerçek ya da tahmin edilen değerler ile diğer yanda gözlemlenen değerler ya da bir tahmin edici arasındaki farkların yakından ilişkili ve sıklıkla kullanılan ölçümlerinden biridir.
