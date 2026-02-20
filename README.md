# 🎬 Deep-Dive Video Not Aracı

Uzun videoları **yapılandırılmış notlara**, **aksiyon maddelerine** ve **aranabilir soru-cevaba** dönüştüren yapay zeka destekli video analiz aracı.

![Deep-Dive Ekran Görüntüsü](docs/images/screenshot.png)

---

## ✨ Özellikler

| Özellik | Açıklama |
|---|---|
| **YouTube & Yerel Dosya** | YouTube URL veya yerel video/ses dosyası desteği |
| **Whisper Transkripsiyon** | OpenAI Whisper ile otomatik konuşma tanıma |
| **Yapılandırılmış Notlar** | LLM destekli detaylı ders notları üretimi |
| **Hybrid RAG Soru-Cevap** | BM25 + FAISS ile hibrit arama, citation-aware yanıtlar |
| **Güven Skoru** | Her yanıta çok faktörlü güven puanı |
| **DOCX İndirme** | Notları Word dosyası olarak dışa aktarma |
| **Çok Dilli** | Orijinal dil veya Türkçe çeviri seçeneği |

---

## 🏗️ Mimari

```
┌────────────────────────────────────────────────────┐
│                  Streamlit Frontend                 │
│            (streamlit_app.py @ :8501)               │
└──────────────────────┬─────────────────────────────┘
                       │ HTTP (httpx)
┌──────────────────────▼─────────────────────────────┐
│                 FastAPI Backend                      │
│               (app/main.py @ :8000)                  │
├─────────────────────────────────────────────────────┤
│  /api/v1/upload       → VideoService                │
│  /api/v1/process      → Transcription + Chunking    │
│                         + Embedding + BM25 Index    │
│  /api/v1/summary      → NotesService (LLM)          │
│  /api/v1/action-items → ActionItemsService (LLM)    │
│  /api/v1/ask          → RAGService (Hybrid RAG)     │
└─────────────────────────────────────────────────────┘
```

---

## 🔬 RAG Pipeline

### Hybrid Retrieval (BM25 + FAISS)

```
Sorgu
  │
  ├─→ FAISS Dense Search (nomic-embed-text)
  │     └─→ Top-K sonuç + cosine similarity skorları
  │
  ├─→ BM25 Sparse Search (rank-bm25)
  │     └─→ Top-K sonuç + BM25 skorları
  │
  └─→ Reciprocal Rank Fusion (RRF)
        ├─→ fused_score = Σ (weight / (k + rank))
        ├─→ dense_weight=0.6, sparse_weight=0.4, k=60
        └─→ Sıralanmış birleşik sonuçlar
```

### Citation-Aware Answering

- LLM'e gönderilen prompt, yapılandırılmış JSON çıktısı zorunlu kılar
- Her yanıt `timestamp`, `quote`, `score` içeren alıntılar içerir
- Çok faktörlü güven skoru: retrieval kalitesi + citation kapsamı + yanıt bütünlüğü

---

## 📁 Proje Yapısı

```
DeepDive_NoteTaker/
├── app/
│   ├── main.py                    # FastAPI uygulama başlangıcı
│   ├── config.py                  # Merkezi yapılandırma (Pydantic Settings)
│   ├── api/
│   │   └── routes.py              # API endpoint'leri
│   ├── models/
│   │   └── schemas.py             # Pydantic veri modelleri
│   ├── services/
│   │   ├── video_service.py       # YouTube indirme & dosya yükleme
│   │   ├── transcription_service.py  # Whisper transkripsiyon
│   │   ├── chunking_service.py    # Token-budget parçalama
│   │   ├── embedding_service.py   # Ollama Embedding + FAISS indeks
│   │   ├── hybrid_retrieval_service.py  # BM25 + RRF fusion
│   │   ├── rag_service.py         # Citation-aware RAG pipeline
│   │   ├── notes_service.py       # Yapılandırılmış not üretimi + DOCX
│   │   ├── action_items_service.py  # Aksiyon maddesi çıkarma
│   │   └── cache_service.py       # Disk cache yönetimi
│   └── utils/
│       ├── helpers.py             # Yardımcı fonksiyonlar
│       └── logger.py              # Loglama yapılandırması
├── frontend/
│   └── streamlit_app.py           # Streamlit arayüzü
├── tests/
│   ├── test_chunking.py
│   └── test_schemas.py
├── docs/
│   └── images/
│       └── screenshot.png         # Uygulama ekran görüntüsü
├── data/                          # Runtime verileri (gitignore)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Kurulum

### 📋 Ön Gereksinimler

Uygulamayı çalıştırmadan önce aşağıdaki araçların sisteminizde kurulu olması gerekmektedir:

| Araç | Minimum Sürüm | Açıklama | Kurulum |
|---|---|---|---|
| **Python** | 3.10+ | Ana programlama dili | [python.org](https://www.python.org/downloads/) |
| **ffmpeg** | 4.0+ | Ses/video dönüştürme (Whisper için gerekli) | Aşağıya bakın |
| **Ollama** | 0.1.0+ | Lokal LLM ve embedding sunucusu | [ollama.com](https://ollama.com/) |
| **Git** | 2.0+ | Versiyon kontrol | [git-scm.com](https://git-scm.com/) |

#### ffmpeg Kurulumu

<details>
<summary><b>🍎 macOS</b></summary>

```bash
brew install ffmpeg
```

> Homebrew yoksa önce kurun: `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`

</details>

<details>
<summary><b>🐧 Linux (Ubuntu/Debian)</b></summary>

```bash
sudo apt update && sudo apt install ffmpeg -y
```

</details>

<details>
<summary><b>🪟 Windows</b></summary>

```powershell
# Chocolatey ile
choco install ffmpeg

# veya Scoop ile
scoop install ffmpeg
```

> Alternatif olarak [ffmpeg.org](https://ffmpeg.org/download.html) adresinden indirip PATH'e ekleyebilirsiniz.

</details>

#### Ollama Kurulumu

1. [ollama.com](https://ollama.com/) adresinden sisteminize uygun Ollama'yı indirin ve kurun
2. Ollama'nın çalıştığından emin olun:
   ```bash
   ollama --version
   ```
3. Ollama servisi otomatik olarak `http://localhost:11434` üzerinde çalışır

### 🔧 Adım Adım Kurulum

#### 1. Repoyu klonlayın

```bash
git clone https://github.com/berraakman/DeepDive_Notes.git
cd DeepDive_Notes
```

#### 2. Python sanal ortamı oluşturun

Proje bağımlılıklarını izole etmek için sanal ortam oluşturun:

```bash
# Sanal ortam oluştur
python3 -m venv .venv

# Sanal ortamı aktifleştir
# macOS / Linux:
source .venv/bin/activate

# Windows:
# .venv\Scripts\activate
```

> 💡 Terminal başlığınızda `(.venv)` yazısını görmelisiniz. Bu, sanal ortamın aktif olduğu anlamına gelir.

#### 3. Bağımlılıkları yükleyin

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> ⏱️ İlk kurulumda Whisper modelleri ve FAISS gibi büyük paketler indirilir, bu birkaç dakika sürebilir.

#### 4. Ollama modellerini indirin

Uygulama iki Ollama modeline ihtiyaç duyar:

```bash
# LLM modeli (metin üretimi için)
ollama pull llama3.1:8b

# Embedding modeli (vektör arama için - zorunlu)
ollama pull nomic-embed-text
```

> 📝 **Not:** LLM modeli olarak istediğiniz modeli kullanabilirsiniz (ör. `mistral`, `gemma2`, `llama3.1:70b`). `.env` dosyasında `LLM_MODEL` değişkenini buna göre güncelleyin. Embedding modeli olarak `nomic-embed-text` önerilir.

#### 5. Ortam değişkenlerini yapılandırın

```bash
# Örnek .env dosyasını kopyalayın
cp .env.example .env
```

`.env` dosyasını bir metin editörü ile açıp ihtiyacınıza göre düzenleyin:

```bash
# .env dosyasını düzenle
nano .env    # veya: code .env, vim .env
```

**Varsayılan Ollama ayarları zaten hazır gelir**, sadece model adını kontrol edin:

```env
# Kullandığınız Ollama modeline göre güncelleyin:
LLM_MODEL=llama3.1:8b          # 4. adımda indirdiğiniz model
EMBEDDING_MODEL=nomic-embed-text # Bu değişmesin
WHISPER_MODEL=base               # tiny (hızlı), base, small, medium (doğru)
```

#### 6. Uygulamayı başlatın

**İki ayrı terminal penceresi** açmanız gerekir:

**Terminal 1 — Backend (FastAPI) :**

```bash
# Sanal ortamın aktif olduğundan emin olun
source .venv/bin/activate

# Backend sunucusunu başlatın
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

> Başarılı olursa şunu görmelisiniz:
> ```
> INFO:     Uvicorn running on http://0.0.0.0:8000
> INFO:     Started reloader process
> ```

**Terminal 2 — Frontend (Streamlit) :**

```bash
# Sanal ortamın aktif olduğundan emin olun
source .venv/bin/activate

# Frontend arayüzünü başlatın
streamlit run frontend/streamlit_app.py --server.port 8501
```

#### 7. Uygulamayı açın

Tarayıcınızda şu adresi açın: **[http://localhost:8501](http://localhost:8501)** 🎉

### ⚡ Hızlı Başlangıç (Tek Komut)

Tüm kurulumu tamamladıktan sonra uygulamayı başlatmak için:

```bash
# Backend ve Frontend'i aynı anda başlat (macOS/Linux)
source .venv/bin/activate && \
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 & \
streamlit run frontend/streamlit_app.py --server.port 8501
```

### 🔍 Sorun Giderme

<details>
<summary><b>❌ "No module named 'whisper'" hatası</b></summary>

Whisper'ın doğru yüklendiğinden emin olun:
```bash
pip install --force-reinstall openai-whisper
```

</details>

<details>
<summary><b>❌ "ffmpeg not found" hatası</b></summary>

ffmpeg'in PATH'te olduğunu doğrulayın:
```bash
ffmpeg -version
```
Eğer bulunamıyorsa, terminal oturumunuzu kapatıp yeniden açın veya ffmpeg'i tekrar kurun.

</details>

<details>
<summary><b>❌ Ollama "connection refused" hatası</b></summary>

Ollama servisinin çalıştığından emin olun:
```bash
# Ollama servisini başlat
ollama serve

# Kontrol et
curl http://localhost:11434/api/tags
```

</details>

<details>
<summary><b>❌ "FAISS index dimension mismatch" hatası</b></summary>

Önceki bir oturumdan kalan uyumsuz index olabilir. `data/` klasörünü temizleyin:
```bash
rm -rf data/faiss_indexes/
```

</details>

<details>
<summary><b>❌ Port zaten kullanımda hatası</b></summary>

Portları kullanan işlemleri bulup kapatın:
```bash
# 8000 portunu kullanan işlemi bul
lsof -i :8000
# veya
lsof -i :8501

# İşlemi sonlandır
kill -9 <PID>
```

</details>

---

## ⚙️ Yapılandırma

`.env` dosyasında ayarlanabilir değişkenler:

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `OPENAI_API_KEY` | `ollama` | Ollama için `ollama`, OpenAI için gerçek anahtar |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | LLM endpoint (Ollama varsayılan) |
| `EMBEDDING_BASE_URL` | `http://localhost:11434/v1` | Embedding endpoint (Ollama varsayılan) |
| `LLM_MODEL` | `gpt-oss:120b-cloud` | Ollama model adı |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding modeli |
| `EMBEDDING_DIMENSION` | `768` | Embedding boyutu |
| `WHISPER_MODEL` | `base` | Whisper model boyutu (`tiny`, `base`, `small`, `medium`) |
| `CHUNK_MAX_TOKENS` | `500` | Parça başına maksimum token |
| `CHUNK_OVERLAP_TOKENS` | `50` | Parçalar arası örtüşme |
| `RAG_TOP_K` | `5` | Arama sonuç sayısı |

---

## 🛠️ Teknoloji Yığını

| Katman | Teknoloji |
|---|---|
| **Frontend** | Streamlit |
| **Backend** | FastAPI, Uvicorn |
| **LLM** | Ollama (lokal, API key gerektirmez) |
| **Transkripsiyon** | OpenAI Whisper (lokal) |
| **Embedding** | nomic-embed-text (Ollama üzerinden) |
| **Vektör Arama** | FAISS (faiss-cpu) |
| **Sparse Arama** | rank-bm25 |
| **Doküman** | python-docx |

---

## 📊 Veri Akışı

```
YouTube URL / Dosya
       │
       ▼
  ┌─────────┐     ┌──────────────┐     ┌───────────┐
  │ yt-dlp  │────▶│ Whisper ASR  │────▶│ Chunking  │
  │ (audio) │     │ (transcript) │     │ (segments)│
  └─────────┘     └──────────────┘     └─────┬─────┘
                                             │
                                    ┌────────┴────────┐
                                    ▼                 ▼
                              ┌──────────┐     ┌──────────┐
                              │  FAISS   │     │  BM25    │
                              │  Index   │     │  Index   │
                              └────┬─────┘     └────┬─────┘
                                   │                │
                                   └───────┬────────┘
                                           ▼
                                    ┌──────────────┐
                                    │  RRF Fusion  │
                                    │  + LLM Q&A   │
                                    └──────────────┘
```

---

## 📝 Lisans

Bu proje eğitim ve kişisel kullanım amaçlıdır.
