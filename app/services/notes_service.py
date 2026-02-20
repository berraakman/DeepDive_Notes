"""
Notes generation service — produce structured hierarchical notes via GPT-4o.
"""

from __future__ import annotations

import json
from io import BytesIO

try:
    from docx import Document
except ImportError:
    Document = None  # type: ignore

from openai import OpenAI

from app.config import get_settings
from app.models.schemas import (
    KeyTimestamp,
    NoteSection,
    StructuredNotes,
    TranscriptSegment,
)
from app.utils.helpers import seconds_to_timestamp
from app.utils.logger import logger

# ── System prompt ────────────────────────────────────────────

NOTES_SYSTEM_PROMPT = """\
Sen, alanında uzman bir profesör ve eğitim materyali yazarısın.
Görevin, video transkriptini analiz ederek KONUYU HİÇ BİLMEYEN BİRİNE SIFIRDAN ÖĞRETEN, TAM KAPSAMLI BİR DERS KİTABI BÖLÜMÜ yazmaktır.

{LANGUAGE_INSTRUCTION}

YAPILANDIRMA:
1.  **Giriş ve Genel Bakış**: Konunun neden önemli olduğunu ve videonun ana tezini anlatan sürükleyici bir giriş.
2.  **Detaylı Konu Anlatımı**: Videodaki her ana fikri ayrı bir başlık altında, **paragraflar dolusu açıklama**, **örnekler** ve **analizlerle** anlat. Yüzeysel maddelerden kaçın. Derinlemesine in.
3.  **Sonuç ve Özet**: Öğrenilenleri toparlayan bir kapanış.

ÇIKTI FORMATI (JSON):
{
  "video_title": "<Dersin/Videonun Başlığı>",
  "overall_summary": "<Giriş ve Genel Bakış paragrafı>",
  "sections": [
    {
      "title": "<Konu Başlığı>",
      "bullet_points": [
        "<Bu başlık altındaki ilk ana fikri detaylandıran uzun, öğretici paragraf>",
        "<İkinci ana fikri, örnekleri ve bağlamı anlatan kapsamlı paragraf>",
        "..."
      ]
    }
  ],
  "key_timestamps": []
}

KURALLAR:
- ASLA "Videoda şöyle deniyor" deme. Doğrudan konuyu anlat ("X, Y'dir çünkü...").
- Bir ders kitabı gibi akıcı, öğretici ve profesyonel bir dil kullan.
- Her bölüm en az 3-4 uzun paragraf (bullet_point) içermeli.
- SADECE geçerli JSON döndür.
"""


class NotesService:
    """Generate structured notes from a video transcript using GPT-4o."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = OpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.llm_base_url,
        )

    def generate_notes(
        self,
        segments: list[TranscriptSegment],
        video_title: str = "İsimsiz Video",
        language: str = "original",
    ) -> StructuredNotes:
        """
        Generate hierarchical structured notes from transcript segments.

        Args:
            segments: Timestamped transcript segments.
            video_title: Title of the video.
            language: 'tr' for Turkish translation, 'original' for source language.

        Returns:
            StructuredNotes object.
        """
        transcript_text = self._format_transcript(segments)

        logger.info("Generating structured notes for '%s' (Lang: %s) …", video_title, language)

        # Determine language instruction
        if language == "tr":
            lang_instr = "ÖNEMLİ: Çıktıyı KESİNLİKLE TÜRKÇE yaz. Transkript hangi dilde olursa olsun, tüm başlıklar ve açıklamalar Türkçe olmalı."
        else:
            lang_instr = "ÖNEMLİ: Notları VİDEONUN KONUŞMA DİLİNDE yaz. (Video İngilizceyse İngilizce, Türkçeyse Türkçe)."

        final_system_prompt = NOTES_SYSTEM_PROMPT.replace("{LANGUAGE_INSTRUCTION}", lang_instr)

        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            messages=[
                {"role": "system", "content": final_system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Video title: {video_title}\n\n"
                        f"TRANSCRIPT:\n{transcript_text}"
                    ),
                },
            ],
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or "{}"
        logger.info("Notes generation complete.")

        return self._parse_response(raw, video_title)

    # ── Helpers ──────────────────────────────────────────────

    @staticmethod
    def _format_transcript(segments: list[TranscriptSegment]) -> str:
        """Format segments into a readable transcript with timestamps."""
        lines: list[str] = []
        for seg in segments:
            ts = seconds_to_timestamp(seg.start)
            lines.append(f"[{ts}] {seg.text}")
        return "\n".join(lines)

    @staticmethod
    def _parse_response(raw_json: str, fallback_title: str) -> StructuredNotes:
        """Parse the LLM JSON response into a StructuredNotes object."""
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            logger.warning("Failed to parse notes JSON; returning empty notes.")
            return StructuredNotes(video_title=fallback_title)

        sections = [
            NoteSection(
                title=s.get("title", "İsimsiz Bölüm"),
                timestamp=s.get("timestamp", ""),
                bullet_points=s.get("bullet_points", []),
            )
            for s in data.get("sections", [])
        ]

        key_timestamps = [
            KeyTimestamp(
                timestamp=k.get("timestamp", ""),
                topic=k.get("topic", "")
            )
            for k in data.get("key_timestamps", [])
        ]

        return StructuredNotes(
            video_title=data.get("video_title", fallback_title),
            overall_summary=data.get("overall_summary", ""),
            sections=sections,
            key_timestamps=key_timestamps,
        )


def generate_docx(notes: StructuredNotes) -> BytesIO:
    """Generate a Word document from StructuredNotes (Textbook Style, No Timestamps)."""
    if not Document:
        return BytesIO(b"python-docx not installed.")

    doc = Document()
    doc.add_heading(notes.video_title, 0)

    doc.add_heading("Giriş ve Genel Bakış", level=1)
    doc.add_paragraph(notes.overall_summary)

    # Note: User requested NO timestamps in DOCX.
    # We skip generated Key Timestamps section completely.

    doc.add_heading("Konu Anlatımı", level=1)
    for section in notes.sections:
        # Use simple title without timestamp
        doc.add_heading(section.title, level=2)
        for point in section.bullet_points:
            # Each 'point' is a paragraph in our new prompt
            doc.add_paragraph(point, style="List Bullet")

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
