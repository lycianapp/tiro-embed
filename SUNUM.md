# Tiro-Embed | Beş dakikalık sunum planı

**Mustafa ARINMIS ve Deniz BUYUKSAHIN** · AkdenizDL26-202651056010-20240808701 · Derin Öğrenme, Rota 2

**Türkçe ceza dosyalarında doğru delil pasajını bulmak**

[Sunum.command](Sunum.command) dosyasını açın. Bu pencere GGUF modellerini doğrudan çalıştırır. [HTML dosyasını](output/Tiro-Embed.html) tarayıcıda açarsanız üç örnek için kayıtlı yanıt görürsünüz. Diğer sorularda tarayıcı metni arayıp ilgili pasajı gösterir. Ok tuşlarıyla ilerleyin. `N` konuşmacı notlarını, `F` tam ekranı açar.

| Süre | Kim | Slayt | Amaç |
|---|---|---|---|
| 0:00-0:15 | Mustafa | 1. Tiro | Maskotu tanıtın. Gerekirse ürün ekranını açın. |
| 0:15-0:40 | Mustafa | 2. Mimari | Arama ve yanıt üretiminde kullanılan modelleri ayırın. |
| 0:40-1:15 | Deniz | 3. Veri kümesi | Eğitim, doğrulama ve test ayrımını anlatın. |
| 1:15-2:00 | Deniz | 4. JSONL | Bir satırı ve pasaj kimliklerini karşılaştırın. |
| 2:00-2:25 | Deniz | 5. Eğitim | Son katmanda hangi ağırlıkların değiştiğini anlatın. |
| 2:25-2:55 | Mustafa | 6. Kod | Kayıp fonksiyonunu ve güncelleme adımını gösterin. |
| 2:55-3:30 | Mustafa | 7. Sıralama | İddianame ve toksikoloji sorularını karşılaştırın. |
| 3:30-4:25 | Mustafa | 8. Sohbet | Bir soru sorun ve yanıtı asıl belgeden kontrol edin. |
| 4:25-5:00 | Deniz | 9. Bulgular | Otomatik etiketlerin sınırlarını belirtin. |

## 1 ve 2. Tiro doğru kaynağı nasıl buluyor?

**Görsel** [Tiro mimarisi](../../deeplearning/proposal/output/diagrams/tiro-architecture.svg). Önce tamamını gösterin. Ardından kırmızı BGE-M3 kutusuna ve iki yanındaki veri işleme ile Chroma kutularına odaklanın.

> Bir avukatın elinde onlarca ifade ve tutanak olduğunu düşünün. Avukat, “Meryem Demirci ışığı saat kaçta söndürdüğünü söyledi?” diye soruyor. Tiro bu belgeleri kullanıcının bilgisayarında işliyor. Metni parçalara ayırıyor, her parçayı bir sayı dizisine dönüştürüyor ve Chroma'ya kaydediyor. Soru gelince aynı model soruyu da kodluyor. Arama sistemi ilgili pasajları getiriyor. Ayrı bir dil modeli bu kaynaklardan yanıt oluşturuyor. Bizim ölçtüğümüz adım, doğru pasajın kaçıncı sırada geldiği.

## 3 ve 4. Bir eğitim örneği nasıl oluşuyor?

> 60 kararın 36'sını eğitime, 12'sini doğrulamaya, 12'sini teste ayırdık. Aynı kararın tüm pasajları aynı grupta kaldı. Eğitimdeki 135 satırda yalnızca 12 soru kalıbı var. Her satır ayrı bir soru ve karar eşleşmesi.

`train-weak.jsonl` dosyasında her satır tek bir UTF-8 JSON nesnesi içerir. Slayttaki örnek kurgusaldır. Gerçek karar metinlerini sunum ekranında açmayın.

| Alan | İçerik |
|---|---|
| `query` | Türkçe bir soru |
| `pos` | Soruyla ilgili bir veya daha fazla pasajın metni |
| `neg` | Aynı karardan seçilen, başka bir delil türüne ait iki aday pasajın metni |

> Kapı açık mıydı, kapalı mıydı? Tanıklar farklı şeyler söylüyor. İkisi de “Tanıklar ne anlattı?” sorusunun cevabı. Sanık ve polis de kapıdan bahsediyor. Bunları zor negatif adayı olarak seçtik. Bu ayrımı otomatik yaptığımız için insan denetimi gerekiyor.

**Show training IDs** ile kimlikleri gösterin. `cases.jsonl` kararları ve pasajları, `mined.json` soru başına pasaj kimliklerini tutar. Eğitici, kimlikleri `base.npz` içindeki özelliklerle eşleştirir. 135 satırın 67'sinde birden fazla pozitif var. Toplam 251 pozitif bağlantı ve 270 negatif aday elde ettik.

## 5 ve 6. Eğitim kodunda ne değişiyor?

> İlk grupta yedi soru var. Her soru için bir pozitif seçiyoruz. İlk deneyde her soru yedi pasajla karşılaşıyor. İkinci deneyde aynı karardan iki aday daha ekliyoruz. Hedef hâlâ matrisin köşegeninde. Kayıp fonksiyonu doğru pasajın puanını yükseltmeyi öğretiyor.

**Open train_models()** ile [eğitim kodunu](experiment.py) açın. `loss.backward()` türevleri hesaplıyor. `opt.step()` yalnızca iki küçük matrisi güncelliyor. [Defterde](finetune.ipynb) bu adımlar ayrı hücrelerde.

## 7. Sıralama

İlk soruda **Embed** ile vektörü hesaplayın. **View all 1,024 values** ile açıp **Escape** ile kapatın. **See full ranking** iki modelin aynı 26 pasajı nasıl sıraladığını gösterir.

- İddianame sorusunda 01.4 numaralı pasaj 4. sıradan 1. sıraya çıkıyor.
- Toksikoloji sorusunda 03.3 numaralı pasaj 2. sıradan 3. sıraya düşüyor.

## 8. Canlı sohbet

**Ask** ile “Meryem Demirci ışığı saat kaçta söndürdüğünü söyledi?” sorusunu gönderin. Tiro-Embed dört pasaj getirecek. Yerel dil modeli yanıtı hazırlarken **Meryem’s statement 05.2** satırını açın. Saat 23:30 bilgisini gösterin. **Escape** ile kapatıp yanıttaki kaynak numarasını karşılaştırın.

Her soru ayrı aranır. Sohbette yalnızca kurgusal Doğu Ekspresi dosyası kullanılır. İlk yanıt model yüklenirken gecikebilir.

## 9. Eğitim gerçekten fark yaratıyor mu?

> On iki ayrı ceza kararında, delil türünü soran 41 örnekte nDCG puanı 0,765'ten 0,819'a çıktı. Ancak bunlar yalnızca 11 farklı soru kalıbıydı. Olayın ayrıntılarına yönelik 24 ek soruda puan 0,966'dan 0,944'e düştü. Şimdilik mevcut modeli koruyoruz. Sonraki adım, gerçek dava dosyalarına özgü soruları ve doğru pasajları birlikte incelemek.
