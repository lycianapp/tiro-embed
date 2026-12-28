# Tiro-Embed | Beş dakikalık sunum planı

**Mustafa ARINMIS ve Deniz BUYUKSAHIN** · AkdenizDL26-202651056010-20240808701 · Derin Öğrenme, Rota 2

**Türkçe ceza dosyalarında doğru delil pasajını bulmak**

Dört slayt ve bir canlı gösterim. Aynı dosyada iki soruyu takip ediyoruz. Aşağıdaki konuşma, şu anda ölçebildiğimiz sonuçlara dayanıyor. Güncel [pilot sonuçları](README.md) ve canlı karşılaştırma aşağıda yer alıyor.

| Süre | Kim | Ekran | Amaç |
|---|---|---|---|
| 0:00-0:35 | Mustafa | 1 · Tiro mimarisi | Avukatın sorusundan kaynak belgeye gitmek |
| 0:35-1:15 | Deniz | 2 · Bir soru, iki pasaj | Kişi adı eşleşse bile doğru delilin gözden kaçabildiğini göstermek |
| 1:15-2:10 | Deniz | 3 · Eğitim örneği | Modelin hangi ayrımı öğrenmesini istediğimizi anlatmak |
| 2:10-3:00 | Mustafa | Demo · Vektör | Türkçe soruyu o anda kodlamak ve vektörü açmak |
| 3:00-4:30 | Mustafa | Demo · Sıralama | Aynı sorunun kaynaklarını yan yana karşılaştırmak |
| 4:30-5:00 | Deniz | 4 · Sonuç ve sonraki deney | Ölçülen bulguyu ve araştırma sorusunu ayırmak |

## 1 · Tiro doğru kaynağı nasıl buluyor?

**Görsel** [Tiro mimarisi](../../deeplearning/proposal/output/diagrams/tiro-architecture.svg). Önce tamamını gösterin. Ardından kırmızı BGE-M3 kutusuna ve iki yanındaki veri işleme ile Chroma kutularına odaklanın.

> Bir avukatın elinde onlarca ifade ve tutanak olduğunu düşünün. Avukat, “Meryem Demirci ışığı saat kaçta söndürdüğünü söyledi?” diye soruyor. Tiro bu belgeleri kullanıcının bilgisayarında işliyor. Metni parçalara ayırıyor, her parçayı bir sayı dizisine dönüştürüyor ve Chroma'ya kaydediyor. Soru gelince aynı model soruyu da kodluyor. Arama sistemi ilgili pasajları getiriyor. Ayrı bir dil modeli bu kaynaklardan yanıt oluşturuyor. Bizim ölçtüğümüz adım, doğru pasajın kaçıncı sırada geldiği.

## 2 · İsim doğru, peki ya delil?

**Görsel** İki belgeyi yan yana koyun. Önce yalnızca soruyu gösterin. Ardından her pasajın ilgili satırını açın.

| [Müfettiş raporu, 07.3](../app/docs/demo-cases/dogu-ekspresi-cinayeti/07-mufettis-raporu.md) | [Meryem'in ifadesi, 05.2](../app/docs/demo-cases/dogu-ekspresi-cinayeti/05-ifade-meryem-demirci.md) |
|---|---|
| “Meryem Demirci'yi tanımıyorum” | “Saat 23:30 civarında ışığı söndürdüm.” |
| İsim geçiyor, saat yok. | Saat burada, isim önceki parçada kalmış. |

> İki metin aynı kurgusal dosyadan. Solda Meryem'in adı açıkça geçiyor. Sağdaki ifadede aradığımız saat var. Peki model sağdaki cümlenin kime ait olduğunu nereden bilecek? Belgeyi böldüğümüzde konuşanın adı bir önceki parçada kaldı. Tiro'nun kullandığı çok dilli BGE-M3 ilk sıraya soldaki raporu getirdi. Bu yüzden iki etkiyi ayrı ayrı ölçeceğiz. İlkinde pasajın bağlamını koruyacağız. İkincisinde modele, birbirine benzeyen ifadeler arasından soruyu yanıtlayanı seçmeyi öğreteceğiz.

## 3 · Model hangi farkı öğrenmeli?

**Görsel** Sunum dosyasından bağımsız, kurgusal bir eğitim örneği. Aynı renkle yalnızca değişen sözcükleri vurgulayın.

> **Tanığa göre sanık binaya ne zaman girdi?**
>
> İlgili · Tanık A, **sanığın** saat 21.30'da binaya **girdiğini** söyledi.  
> İlgili · Tanık B, **sanığın** saat 21.45'te binaya **girdiğini** söyledi.  
> Zor negatif · Tanık A, **polislerin** saat 22.15'te binaya **girdiğini** söyledi.  
> Zor negatif · Tanık A, **sanığın** saat 21.30'da binadan **çıktığını** söyledi.

> İlk iki tanık farklı saatler veriyor. İki ifade de avukatın sorusuyla ilgili. Hangisinin doğru olduğuna model karar vermiyor. Üçüncü satırda binaya giren kişi farklı, son satırdaysa olayın yönü değişiyor. Bu yanıltıcı örneklere zor negatif diyoruz. İlk denemede 60 ceza kararını eğitim, doğrulama ve test için ayırdık. Belge türünden otomatik etiket ürettik. Aynı karar içindeki benzer ama farklı türdeki pasajları zor negatif adayı olarak seçtik. Kontrastif eğitimle ilgili pasajları soruya yaklaştırmayı hedefledik. Mac üzerinde BGE-M3'ün son katmanındaki bir ağırlık matrisini iki kez uyarladık. Bir denemede ek zor negatifleri kullandık, diğerinde kullanmadık. Etiketler henüz insan denetiminden geçmedi.

Teknik ayrıntıları küçük bir satırda tutun. BGE-M3 Q8 · CLS · 1.024 boyut · LoRA, rank 16 · 81.920 eğitilebilir parametre · öğrenme oranı 0,002 · 8 tur.

## Canlı gösterim · Sorudan delile

**Hazırlık** Terminalde `../app/backend/.venv/bin/python demo.py f20` komutuyla iki modeli deneyin. `--full` seçeneği tüm vektörü gösterir. Pasajları her modelle önceden ayrı ayrı kodlayın. Aynı 26 pasajı aynı sırayla kullanın. Model adını, metin biçimini ve aramanın yalnızca vektörlerle yapıldığını ekranda gösterin. Örnek sorgunun vektörünü canlı gösterim sırasında yeniden hesaplayın. Aşağıdaki kayıt, canlı ekran hazırlanana kadar kullanılabilecek bir ön ölçümdür.

### 2:10-3:00 · Vektörü aç

1. “Meryem Demirci ışığı saat kaçta söndürdüğünü söyledi?” sorusunu yazın ve soruyu terminalde `../app/backend/.venv/bin/python demo.py f34` komutuyla çalıştırın.
2. Boyut, norm, gerçek işlem süresi ve ilk sekiz değeri gösterin. `--full` seçeneğiyle 1.024 değeri kısa süreliğine açın. Süreyi yalnızca canlı ölçüm varsa söyleyin.
3. Kayıtlı örneği göstermek gerekirse [ölçüm dosyasında](demo-observations.json) `queries.f34.full_normalized_query_vector` alanını açın. Bu durumda “önceden kaydedilmiş çıktı” deyin.

Gerçek BGE-M3 Q8 ön ölçümünün ilk sekiz değeri, altı ondalık basamağa yuvarlanmıştır.

```text
[-0.018140,  0.014981, -0.026880, -0.031946,
 -0.034382, -0.028472,  0.005630, -0.015684]
```

> Burada sorunun sayısal karşılığını görüyorsunuz. Dizinin tamamında 1.024 sayı var. Belgelerin her parçası için de aynı işlemi yaptık. Şimdi bu sorunun vektörünü aynı modelin ürettiği 26 pasaj vektörüyle karşılaştırıyoruz. Kosinüs benzerliğine göre sıralayınca hangi cümle en üste çıkıyor, birlikte bakalım.

### 3:00-4:30 · Kaynağı aç ve sıralamaları karşılaştır

**Bugün gösterilebilen sonuçlar** Kurgusal Doğu Ekspresi dosyası, yedi Markdown belgesi, altı örnek soru. Tabloda seçtiğimiz kaynak pasajın sırası var. 1 en iyi sıra.

| Soru | BM25 | BGE-M3 Q8 | Aynı BGE-M3 Q8, konuşanın adı eklenince |
|---|---:|---:|---:|
| Meryem ışığı kaçta söndürdü? | 1 | 2 | 1 |
| Hülya Hatun olay gecesi ne duyduğunu söyledi? | 4 | 8 | 1 |
| Hülya'nın kendi mendilindeki harf neydi? | 2 | 1 | 1 |

1. Meryem sorusunun ilk iki sonucunu açın. Müfettiş raporunda saatin geçmediğini ve ifadenin **23:30** bilgisini taşıdığını gösterin.
2. İkinci soruya geçin. [Hülya'nın ifadesinde](../app/docs/demo-cases/dogu-ekspresi-cinayeti/06-ifade-hulya-hatun.md) “Kompartımanımın yanında biri fısıldaştı, bir kapı kapandı.” satırını açın. Bu pasajın 8. sıradan 1. sıraya geçişini gösterin.
3. Üçüncü satırda her iki BGE koşulunun da aynı sırayı verdiğini belirtin. BM25'in ilk soruda doğrudan doğru pasajı bulduğunu da söyleyin.

> Bu iki sütunda modelin ağırlıkları aynı. Üç ifade tutanağındaki her parçanın başına kimin konuştuğunu ekledik. Meryem'in cevabı ikinci sıradan birinciye çıktı. Hülya'nın duyduklarını anlatan pasaj ise ilk beşe bile girmiyordu. Konuşanın adını koruduğumuzda ilk sıraya geldi. Bu küçük örnek bize önemli bir deney kuralı veriyor. Eğitimin etkisini ölçerken iki modele de aynı metni vermeliyiz.

**Canlı model karşılaştırması** İlk örneğin ardından aynı 26 pasajda iki modeli çalıştırın. Her iki modelde de ham pasajları kullanın. Yalnızca ilgili pasajın sırasını karşılaştırın.

- `../app/backend/.venv/bin/python demo.py f20` ile sevk maddelerini sorun. İddianamedeki 01.4 numaralı pasaj 4. sıradan 1. sıraya çıkıyor.
- `../app/backend/.venv/bin/python demo.py f05` ile toksikoloji bulgusunu sorun. Doğru pasaj 2. sıradan 3. sıraya düşüyor.

İngilizce model karşılaştırması henüz yapılmadı. Asıl kontrol, Tiro'da kullanılan çok dilli BGE-M3.

## 4 · Eğitim gerçekten fark yaratıyor mu?

> On iki ayrı ceza kararında, delil türünü soran 41 örnekte nDCG puanı 0,765'ten 0,819'a çıktı. Ancak bunlar yalnızca 11 farklı soru kalıbıydı. Olayın ayrıntılarına yönelik 24 ek soruda puan 0,966'dan 0,944'e düştü. Şimdilik mevcut modeli koruyoruz. Sonraki adım, gerçek dava dosyalarına özgü soruları ve doğru pasajları birlikte incelemek.

**Prova kuralı** 4:30'da sonuç slaydına geçin. Süre kısalırsa konuşan adı deneyini tek cümlede özetleyip iki modelin canlı karşılaştırmasına öncelik verin.
