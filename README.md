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

### Gereksinimler

- Python 3.10+
- ffmpeg (`brew install ffmpeg`)
- [Ollama](https://ollama.com/) (lokal LLM ve embedding)

### Adımlar

```bash
# 1. Repoyu klonla
git clone https://github.com/your-username/DeepDive_NoteTaker.git
cd DeepDive_NoteTaker

# 2. Ollama modellerini indir
ollama pull gpt-oss:120b-cloud    # LLM (veya başka bir model)
ollama pull nomic-embed-text       # Embedding modeli

# 3. Sanal ortam oluştur
python -m venv .venv
source .venv/bin/activate

# 4. Bağımlılıkları yükle
pip install -r requirements.txt

# 5. Ortam değişkenlerini ayarla
cp .env.example .env
# .env dosyasını ihtiyaca göre düzenle (varsayılan Ollama ayarları hazır)

# 6. Backend'i başlat
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 7. Frontend'i başlat (yeni terminal)
streamlit run frontend/streamlit_app.py --server.port 8501
```

Tarayıcıda [http://localhost:8501](http://localhost:8501) adresini aç.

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
