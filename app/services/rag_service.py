"""
RAG Q&A service — retrieve relevant chunks via hybrid search (BM25 + FAISS)
and generate citation-aware, confidence-scored answers via LLM.

Pipeline:
    User Question
      │
      ▼
    Hybrid Retrieval (BM25 + FAISS + RRF)
      │
      ▼
    Context Assembly (timestamps + scores)
      │
      ▼
    LLM Generation (citation-enforced prompt)
      │
      ▼
    Structured Output: {answer, citations[], confidence}
"""

from __future__ import annotations

import json
import math

from openai import OpenAI

from app.config import get_settings
from app.models.schemas import Citation, QAResponse
from app.services.embedding_service import EmbeddingService
from app.services.hybrid_retrieval_service import HybridRetrievalService, RetrievalResult
from app.utils.helpers import seconds_to_timestamp
from app.utils.logger import logger

# ── System prompt ────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """\
Sen, video transkriptini analiz eden uzman bir asistansın.
Sana BAĞLAM (timestamp'li metin parçaları ve ilgililik skorları) ve bir SORU verilecek.

GÖREVİN:
1. ÖNCE: Sorunun yazıldığı dili TESPİT ET (Türkçe, İngilizce, vb.).
2. SONRA: Yanıtını KESİNLİKLE tespit ettiğin bu dilde yaz.
   - Soru Türkçe ise → Yanıt TÜRKÇE olmalı.
   - Soru İngilizce ise → Yanıt İNGİLİZCE olmalı.
   - Bağlamın dili önemli değil; sorunun dili belirleyicidir.

CITATION KURALLARI:
- Her iddiayı bağlamdan bir zaman damgası ile destekle.
- Alıntıları (quote) bağlamdan birebir veya özetleyerek al.
- Her citation'a kaynak bölümün ilgililik skorunu ekle.
- Bağlamda karşılığı OLMAYAN bilgiyi KESİNLİKLE YAZMA (hallucination yasak).

ÇIKTI FORMATI (ZORUNLU JSON):
{
  "answer": "<sorunun dilinde detaylı yanıt, metin içinde [timestamp] referansları ile>",
  "citations": [
    {
      "timestamp": "<başlangıç-bitiş, ör: 02:30-05:12>",
      "quote": "<bağlamdan alıntı>",
      "score": <ilgililik skoru, 0.0-1.0 arası float>
    }
  ]
}

KURALLAR:
- Sadece verilen bağlama göre yanıt ver.
- Bağlam yetersizse, bunu sorunun dilinde belirt ("Bu konuda yeterli bilgi bulunamadı").
- En az 1, en fazla 5 citation ekle.
- SADECE geçerli JSON döndür.
"""


class RAGService:
    """
    Retrieval-Augmented Generation Q&A over video transcripts.

    Uses hybrid retrieval (BM25 + FAISS) for better recall and
    generates citation-aware answers with confidence scoring.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        hybrid_service: HybridRetrievalService | None = None,
    ) -> None:
        self.settings = get_settings()
        self.client = OpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.llm_base_url,
        )
        self.embedding_service = embedding_service or EmbeddingService()
        self.hybrid_service = hybrid_service or HybridRetrievalService(
            embedding_service=self.embedding_service,
        )

    def ask(self, video_id: str, question: str) -> QAResponse:
        """
        Answer a user question using hybrid RAG over the video's transcript.

        1. Retrieve relevant chunks via hybrid search (BM25 + FAISS + RRF).
        2. Assemble context with timestamps and scores.
        3. Generate citation-aware answer via LLM.
        4. Compute confidence score.

        Args:
            video_id: Identifier of the processed video.
            question: User's natural-language question.

        Returns:
            QAResponse with answer, structured citations, and confidence score.
        """
        # 1. Hybrid Retrieval
        results = self.hybrid_service.search(video_id, question)

        if not results:
            return QAResponse(
                question=question,
                answer="Bu video için ilgili içerik bulunamadı. Lütfen videonun işlendiğinden emin olun.",
                citations=[],
                confidence=0.0,
            )

        # 2. Build context string with metadata
        context_parts: list[str] = []
        for r in results:
            ts_start = seconds_to_timestamp(r.chunk.start_time)
            ts_end = seconds_to_timestamp(r.chunk.end_time)
            topic = r.chunk.topic_label or "—"
            context_parts.append(
                f"[{ts_start}-{ts_end}] "
                f"(konu: {topic}, ilgililik: {r.fused_score:.3f}, "
                f"dense: {r.dense_score:.3f}, bm25: {r.sparse_score:.3f})\n"
                f"{r.chunk.text}"
            )
        context_str = "\n\n---\n\n".join(context_parts)

        logger.info(
            "RAG hybrid query: '%s' — %d chunks retrieved (top fused: %.3f, top dense: %.3f)",
            question[:60],
            len(results),
            results[0].fused_score if results else 0,
            results[0].dense_score if results else 0,
        )

        # 3. Generate answer
        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"BAĞLAM:\n{context_str}\n\n"
                        f"SORU:\n{question}"
                    ),
                },
            ],
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or "{}"

        # 4. Parse response and compute confidence
        return self._parse_response(question, raw, results)

    # ── Parsing & Confidence ─────────────────────────────────

    def _parse_response(
        self,
        question: str,
        raw_json: str,
        retrieval_results: list[RetrievalResult],
    ) -> QAResponse:
        """
        Parse LLM JSON response and compute overall confidence score.

        Confidence is calculated as:
            confidence = retrieval_confidence × citation_ratio × completeness

        Where:
            - retrieval_confidence = sigmoid of mean fused score (normalised)
            - citation_ratio = min(1.0, num_citations / expected_citations)
            - completeness = 1.0 if answer is non-empty, 0.0 otherwise

        Args:
            question: Original user question.
            raw_json: Raw LLM JSON output.
            retrieval_results: Hybrid retrieval results (for score computation).

        Returns:
            Fully populated QAResponse.
        """
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            logger.warning("Failed to parse RAG response JSON.")
            return QAResponse(
                question=question,
                answer="Üzgünüm, yanıt oluşturulurken bir hata oluştu.",
                citations=[],
                confidence=0.0,
            )

        # Extract answer
        answer = data.get("answer", "Yanıt oluşturulamadı.")

        # Extract citations
        raw_citations = data.get("citations", [])
        citations: list[Citation] = []
        for c in raw_citations:
            if isinstance(c, dict):
                citations.append(
                    Citation(
                        timestamp=c.get("timestamp", ""),
                        quote=c.get("quote", ""),
                        score=float(c.get("score", 0.0)),
                    )
                )

        # Compute confidence
        confidence = self._compute_confidence(retrieval_results, citations, answer)

        return QAResponse(
            question=question,
            answer=answer,
            citations=citations,
            confidence=round(confidence, 3),
        )

    @staticmethod
    def _compute_confidence(
        retrieval_results: list[RetrievalResult],
        citations: list[Citation],
        answer: str,
    ) -> float:
        """
        Compute overall answer confidence score (0.0 – 1.0).

        Components:
            1. retrieval_quality: How relevant were the retrieved chunks?
               → sigmoid of mean fused score, scaled to [0, 1]
            2. citation_coverage: Did the LLM cite enough sources?
               → ratio of actual citations to expected (capped at 1.0)
            3. answer_completeness: Is the answer non-trivial?
               → 1.0 if > 20 chars, 0.5 otherwise

        Final: geometric mean of all three components.
        """
        # 1. Retrieval quality
        if retrieval_results:
            mean_fused = sum(r.fused_score for r in retrieval_results) / len(retrieval_results)
            # Sigmoid normalisation: maps any score range to (0, 1)
            retrieval_quality = 1.0 / (1.0 + math.exp(-50 * (mean_fused - 0.01)))
        else:
            retrieval_quality = 0.0

        # 2. Citation coverage
        expected_citations = max(1, min(len(retrieval_results), 3))
        citation_coverage = min(1.0, len(citations) / expected_citations)

        # 3. Answer completeness
        answer_completeness = 1.0 if len(answer.strip()) > 20 else 0.5

        # Geometric mean
        if retrieval_quality == 0 or citation_coverage == 0:
            return 0.0

        confidence = (retrieval_quality * citation_coverage * answer_completeness) ** (1 / 3)

        return min(1.0, max(0.0, confidence))
