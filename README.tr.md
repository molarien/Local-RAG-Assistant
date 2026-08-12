# Yerel RAG Asistanı

*[English README](README.md)*

Tamamen çevrimdışı çalışan bir doküman soru-cevap asistanı. `.txt` veya `.pdf`
dosyalarını yükleyin, indeksleyin ve soru sorun — cevaplar yalnızca sizin
dokümanlarınıza dayanır ve kaynak gösterir. Hiçbir veri makinenizden çıkmaz.

Yerel bir RAG (Retrieval-Augmented Generation) projesi olarak yazıldı: yerel bir
SQLite deposundan ilgili metin parçalarını **çek** (retrieve), prompt'u bunlarla
**zenginleştir** (augment) ve yerel bir LLM ile cevabı **üret** (generate).

## Model çalışma zamanı: Foundry Local veya Ollama

Pipeline hiçbir yerde doğrudan bir model SDK'sı çağırmaz; her şey
`src/provider.py` üzerinden geçer. Bu modül RAG'in ihtiyaç duyduğu iki işlemi
(metni vektöre gömme, sohbet tamamlama) iki çalışma zamanı için de uygular:

| `RAG_PROVIDER` | Çalışma zamanı | Sohbet modeli | Gömme (embedding) modeli |
|---|---|---|---|
| `ollama` (varsayılan) | [Ollama](https://ollama.com) | `qwen2.5` | `bge-m3` |
| `foundry` | [Microsoft Foundry Local](https://learn.microsoft.com/azure/ai-foundry/foundry-local/) | `phi-3.5-mini` | `qwen3-embedding-0.6b` |

Foundry Local, localhost üzerinde OpenAI uyumlu bir API sunar; bu yüzden ilgili
backend, `FoundryLocalManager`'ın bildirdiği adrese yönlendirilmiş sıradan bir
OpenAI SDK istemcisinden ibarettir — yine tamamen çevrimdışıdır, bulut hesabı
gerektirmez. Sabit dosya adları yerine model *alias*'ları kullanılır
(`phi-3.5-mini`), çünkü Foundry SDK'sı bir alias'ı makinenin donanımına
(CPU/GPU/NPU) uygun varyanta çözer ve ilk kullanımda indirir.

> **Ollama neden varsayılan:** Geliştirme makinesinde Foundry Local'ın MSIX
> yükleyicisi, kurum tarafından yönetilen bir MDM politikası (Group Policy ile
> kapatılmış sideloading) tarafından engellendiği için kurulamadı ve `foundry`
> backend'i bu makinede uçtan uca çalıştırılamadı. Doğrulanan kısımlar:
> backend'in sohbet/gömme çağrı kodu OpenAI uyumlu bir uç noktaya karşı düzgün
> çalışıyor ve Foundry SDK'sının manager API'si
> (`get_model_info`/`download_model`/`load_model`/`endpoint`/`api_key`) buradaki
> kullanımla birebir uyuşuyor. Bu makinede denenemeyen tek şey servisin kendi
> başlatma (bootstrap) adımı. Foundry Local'ın kurulabildiği bir makinede tek
> gereken değişiklik `RAG_PROVIDER=foundry`.

Çalışma zamanını değiştirmek gömme modelini de değiştirir ve iki farklı gömme
modelinden çıkan vektörler karşılaştırılabilir değildir. Bu yüzden gömme modeli
indeksleme sırasında veritabanına kaydedilir; uyuşmayan bir indekse sorulan soru,
sessizce anlamsız sonuç döndürmek yerine "dokümanları yeniden indeksleyin"
hatasıyla durur.

## Mimari

```
soru -> çok kısa/boş mu? -> sabit "bilmiyorum" cevabı (başka hiçbir şey çalışmaz)
     -> gömme (çalışma zamanı) -> hibrit anlamsal+sözcüksel arama (SQLite) -> en iyi k parça
     -> en yüksek skor eşiğin altında mı? -> sabit "bilmiyorum" cevabı (sohbet modeli hiç çağrılmaz)
     -> değilse: bağlamla prompt -> sohbet modeli (çalışma zamanı) -> kalite kontrolü
     -> geçti mi? -> cevap + kaynaklar   |   geçmedi mi? -> alıntıya dayalı yedek cevap
```

- `src/config.py` — çalışma zamanı seçimi, model adları, parça boyutu/örtüşmesi, top-k, benzerlik eşiği, hibrit skor ağırlığı
- `src/provider.py` — model çalışma zamanı soyutlaması (Foundry Local / Ollama); bir model SDK'sına dokunan tek modül
- `src/db.py` — SQLite şeması ve sorguları (`chunks` tablosu: id, source, content, embedding)
- `src/ingest.py` — parçalama (doğal sınırdan bölme + örtüşme), gömme ve dokümanları saklama
- `src/retrieval.py` — hibrit getirme: kosinüs benzerliği (anlamsal) + anahtar kelime örtüşmesi (sözcüksel)
- `src/qc.py` — cevap kalite kontrolü (dayanak oranı + tekrar denetimi) ve deterministik alıntı tabanlı yedek cevap
- `src/llm.py` — RAG cevap üretimi; eşik kapısı ile QC/yedek akışını yönetir, ayrıca tüm dokümanı özetler
- `src/main.py` — CLI: terminalden soru sorma (veritabanı boşsa ilk çalıştırmada otomatik indeksler)
- `src/app.py` — Streamlit web arayüzü
- `src/test_qa.py` — otomatik test paketi (bkz. `docs/test_report.md`)

### Halüsinasyona karşı tasarım

Küçük bir yerel modelin "yalnızca bağlamdan cevapla" talimatına kendi başına tam
uyacağına güvenilemeyeceği için üç bağımsız koruma katmanı var:

0. **Boş soru koruması** (`config.py` içindeki `MIN_QUESTION_CHARS`): boş ya da
   boşa yakın bir sorgunun anlamı yoktur, ama gömme vektörü yine de *bir*
   parçaya en çok benzer — bu kontrol olmasa asistan sorulmamış bir soruyu
   cevaplardı. Böyle girdiler getirme adımı çalışmadan reddedilir.
1. **Benzerlik eşiği kapısı** (`config.py` içindeki `MIN_SIMILARITY`): en iyi
   parçanın skoru bile eşiğin altındaysa sohbet modeli hiç çağrılmaz, doğrudan
   sabit bir ret cevabı döner. Konu dışı soruların neredeyse anında, konu içi
   soruların birkaç saniyede cevaplanmasının sebebi de budur.
2. **Cevap kalite kontrolü** (`src/qc.py`): model çağrıldığında bile cevabı
   asgari bir "dayanak oranı" (cevaptaki ifadelerin ne kadarının getirilen
   bağlamda gerçekten geçtiği) ve tekrar açısından denetlenir. Cevap kalırsa,
   yerine doğrudan kaynak parçalardan kurulan deterministik bir alıntı cevabı
   konur — araya LLM girmediği için bu cevabın kendisi halüsinasyon üretemez.
   Arayüz ve CLI, bu yedeğin kullanıldığını belirtir.

Getirme adımının kendisi **hibrit**tir: anlamsal (gömme vektörlerinde kosinüs
benzerliği) ve sözcüksel (anahtar kelime örtüşmesi) skorlar birlikte kullanılır,
böylece birebir kelime eşleşmeleri yalnızca gömme aramasına bırakılıp kaçmaz.
Sözcüksel kısım bir ceza değil, yalnızca bonus olarak eklenir
(`LEXICAL_BONUS_WEIGHT`): dokümanlardan farklı bir dilde sorulan sorunun anahtar
kelime örtüşmesi haklı olarak sıfıra yakındır ve bu yüzden aşağı çekilmemelidir.

## Kurulum

Sanal ortamı oluşturup ortak bağımlılıkları kurun:

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

Ardından iki çalışma zamanından birini kurun.

### Seçenek A — Ollama (varsayılan)

[Ollama](https://ollama.com)'yı kurun ve modelleri indirin:

```bash
ollama pull qwen2.5
ollama pull bge-m3
```

### Seçenek B — Microsoft Foundry Local

Foundry Local'ı kurun (Windows'ta `winget install Microsoft.FoundryLocal`,
macOS'ta `brew install microsoft/foundrylocal/foundrylocal`), sonra:

```powershell
.\.venv\Scripts\pip.exe install -r requirements-foundry.txt
$env:RAG_PROVIDER = "foundry"
```

Modeller ilk çalıştırmada otomatik indirilir. Çalışma zamanını değiştirdikten
sonra dokümanları bir kez yeniden indeksleyin (`python src\ingest.py`), çünkü iki
çalışma zamanı farklı gömme modelleri kullanır.

## Çalıştırma

### Web arayüzü (Streamlit)

```powershell
.\.venv\Scripts\streamlit.exe run src\app.py
```

`http://localhost:8501` adresinde açılır. Oradan:

1. Kenar çubuğundan `.txt` / `.pdf` dosyalarını yükleyin.
2. **Re-index documents** düğmesine basın.
3. Sohbet kutusundan sorun; "bu dosya ne hakkında" tarzı sorular için kenar
   çubuğundaki **Summarize a document** özelliğini kullanın.

### CLI

```powershell
.\.venv\Scripts\python.exe src\main.py
```

Veritabanı boşsa ilk çalıştırmada `documents/` klasörünü otomatik indeksler, sonra
soru döngüsüne girer. Boş satırda Enter'a basınca çıkar.

Arayüzlerden hiçbirini açmadan yalnızca yeniden indekslemek için:
```powershell
.\.venv\Scripts\python.exe src\ingest.py
```

İndeksleme, çağrı başına bir dokümanın tamamını gömer ve tek işlemde yazar; eski
indeksi ancak bütün dokümanlar başarıyla gömüldükten sonra siler — çalışma zamanı
ortada hata verirse veritabanı boş kalmaz, mevcut indeks yerinde durur.

## Test

```powershell
.\.venv\Scripts\python.exe src\test_qa.py
```

Cevaplanabilir ve cevaplanamaz sorulardan oluşan sabit bir küme çalıştırır (diller
arası vakalar dahil: İngilizce dokümanlara Türkçe sorular) ve `docs/test_report.md`
dosyasına geçti/kaldı raporu yazar. Güncel sonuç: `documents/` klasöründeki üç
dokümanla **16/16**. Yüklenen bir ders izlencesi PDF'ine dair iki ek vaka yalnızca
o PDF indekslenmişse otomatik olarak çalışır, böylece temiz bir kopyada yanlış
başarısızlık raporlanmaz.

Konu dışı sorgular bir saniyenin altında, boş sorgular ise anında sonuçlanır:
soru uzunluğu kontrolü ve benzerlik eşiği kapısı, modelin doğru reddetmesine
güvenmek yerine hem gömme hem sohbet modelini tamamen devre dışı bırakır.

## Başarım

Geliştirme makinesinde (RTX 4050 dizüstü GPU, 6 GB VRAM; `qwen2.5` sohbet
modeli, `bge-m3` gömme modeli):

- Tipik bir soru: ~10–13 sn

Bu, plandaki ~1–3 sn hedefinin gerisinde. Sebep modellerin yavaşlığı değil, VRAM:
`qwen2.5` tek başına ~5,1 GB kullanıyor ve 6 GB'lık karta ancak sığıyor, dolayısıyla
`bge-m3` (1,2 GB) aynı anda yüklü kalamıyor — Ollama, diğerine ihtiyaç duyulduğu her
seferde (önce sorguyu gömme, sonra sohbet modeli) birini boşaltıp diğerini yeniden
yüklüyor. `phi3` (2,2 GB) gibi daha küçük bir sohbet modeliyle iki model de bellekte
kalabiliyor ve gecikme ~2 sn'ye düşüyor; ancak testlerde belirgin biçimde daha az
güvenilirdi — bağlamda açıkça bulunan bazı soruları hem İngilizce hem Türkçe olarak
cevaplamayı reddetti. Doğruluk burada hızdan önemli olduğu için varsayılan `qwen2.5`
bırakıldı; GPU'nuzun VRAM'i daha büyükse (8 GB+) iki model birden sığar ve qwen2.5'in
doğruluğunu phi3'ün hızıyla alırsınız. Başka modeller denemek için
`src/config.py` içindeki `OLLAMA_CHAT_MODEL` değiştirilebilir.

`fetch_all_chunks()` her sorguda benzerlik hesabı için bütün gömme vektörlerini
belleğe yükler — bu ölçekteki bir doküman kümesi için sorun değil, ama bilgi tabanı
binlerce parçaya çıksaydı gerçek bir vektör indeksi (ya da SQL tarafında benzerlik
hesabı) gerekirdi.

## Tasarım notları / bilinen sınırlar

- **Parçalama**: paragraflar boş satırlardan bölünür; `CHUNK_SIZE_CHARS`
  (800 karakter) sınırını aşan paragraflar ham karakter kesmesi yerine en yakın
  doğal sınırdan (paragraf sonu, cümle sonu, diğer noktalama, sonra kelime
  sınırı) bölünür — bu özellikle PDF'lerde önemli, çünkü PDF'ten çıkarılan
  metinde genelde paragraf araları boş satır içermez. Ardışık parçalar kelime
  hizalı küçük bir örtüşme (`CHUNK_OVERLAP_CHARS`) paylaşır, böylece parça
  sınırında bağlam kopmaz.
- **Parça düzeyinde getirme, doküman geneli sorulara uygun değil.** "Bu dosya ne
  hakkında" gibi belirsiz bir soruda eşleşecek belirgin anahtar kelime yoktur, bu
  yüzden doğru parçalar top-k'ye girmeyebilir. Bunun için **Summarize a document**
  özelliğini kullanın — getirme adımını atlayıp dokümanın tamamını modele verir.
- **Diller arası sorgular çok dilli bir gömme modeli gerektirir.** İlk kullanılan
  gömme modeli (`nomic-embed-text`) pratikte yalnızca İngilizceydi: İngilizce
  dokümanlara sorulan Türkçe bir soru her parça için gürültü seviyesinin biraz
  üstünde skor alıyordu, dolayısıyla hiçbir şey güvenle getirilemiyordu. Çok dilli
  `bge-m3`'e geçmek bunu çözdü — Türkçe sorular artık İngilizce dokümanlardan
  doğru şekilde getirip cevaplıyor.
- **Küçük/hızlı sohbet modelleri tutarsız biçimde reddediyor.** `llama3.2:1b` ve
  `phi3`, getirilen bağlamda cevap açıkça yer aldığı halde zaman zaman
  "bilmiyorum" dedi; `qwen2.5` dayanak talimatlarına belirgin biçimde daha
  güvenilir uyduğu için varsayılan olarak seçildi — hız pahasına (yukarıdaki
  Başarım bölümüne bakın).
- **Küçük modeller çok dilli üretimde kayabiliyor.** Türkçe bir soruda `qwen2.5`
  cevabın içine ara sıra başka dilden bir kelime karıştırabiliyor; içerik ve
  kaynak doğru kalıyor, ama ifade her zaman tek dilde olmuyor.
- Yeniden indeksleme `chunks` tablosunu tamamen silip baştan kurar — artımlı
  değildir.
