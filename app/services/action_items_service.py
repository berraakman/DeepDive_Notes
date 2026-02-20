"""
Action items extraction service — detect tasks, recommendations,
follow-ups, and resources from a video transcript.
"""

from __future__ import annotations

import json

from openai import OpenAI

from app.config import get_settings
from app.models.schemas import ActionItem, ActionItemType, TranscriptSegment
from app.utils.helpers import seconds_to_timestamp
from app.utils.logger import logger

# ── System prompt ────────────────────────────────────────────

ACTION_ITEMS_SYSTEM_PROMPT = """\
Sen, videodaki eğitici içeriği analiz eden ve izleyici için kişiselleştirilmiş bir Gelişim Koçusun.
Görevin sadece söylenenleri not almak değil, izleyicinin bu konuyu öğrenmesi ve hayatına uygulaması için
SOMUT, AKILLI ve EYLEME DÖNÜK bir yol haritası çıkarmaktır.

ÖNEMLİ: Çıktıyı videonun/transkriptin dilinde ver.
Transkript Türkçeyse Türkçe, İngilizceyse İngilizce yaz.

Aşağıdaki yapıda bir JSON nesnesi döndür:
{
  "action_items": [
    {
      "type": "<task | recommendation | follow_up | resource>",
      "description": "<açık, uygulanabilir görev tanımı>",
      "timestamp": "<ilgili konunun başladığı an>",
      "priority": "<low | medium | high>"
    }
  ]
}

Tanımlar ve Beklentiler:
1. task (GÖREV): İzleyicinin konuyu pekiştirmek için yapması gereken PRATİK uygulama.
   - ÖRNEK: "Videoda anlatılan X yöntemini kullanarak kendi projenizde bir deneme yapın."
   - ÖRNEK: "Yazarın bahsettiği 3 adımlı sabah rutinini yarın sabah uygula."
   - Videoda açıkça "bunu yapın" denmese bile, konuyu anlamak için yapılması gerekenleri sen türet.

2. recommendation (ÖNERİ): Konuşmacının bahsettiği zihniyet, strateji veya ipuçları.
   - ÖRNEK: "Kod yazarken hatalara takılmak yerine önce mantığı kurmaya odaklanın."

3. follow_up (ARAŞTIR): Videoda yüzeysel geçilen ama derinleşilmesi gereken konular.
   - ÖRNEK: "Videoda bahsedilen 'Pareto İlkesi' hakkında daha fazla okuma yap."

4. resource (KAYNAK): Bahsedilen somut araçlar, kitaplar veya web siteleri.

KURALLAR (KESİN):
- "Videoyu beğen", "Abone ol", "Yorum yap", "Bildirimleri aç" gibi sosyal medya çağrılarını ASLA ekleme.
- "Açıklamadaki linke tıkla" gibi jenerik yönlendirmeleri ekleme (eğer spesifik bir kaynak değilse).
- Edilgen değil, ETKEN ve EMİR kipi kullan ("Yapılmalı" değil "Yap").
- Sadece söylenenleri kopyalama; konuyu ANALİZ ET ve izleyiciye koçluk yap.
- SADECE geçerli JSON döndür.
"""


class ActionItemsService:
    """Extract structured action items from video transcripts via GPT-4o."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = OpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.llm_base_url,
        )

    def extract_action_items(
        self,
        segments: list[TranscriptSegment],
    ) -> list[ActionItem]:
        """
        Extract action items from transcript segments.

        Args:
            segments: Timestamped transcript segments.

        Returns:
            List of ActionItem objects.
        """
        transcript_text = self._format_transcript(segments)

        logger.info("Extracting action items …")

        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            messages=[
                {"role": "system", "content": ACTION_ITEMS_SYSTEM_PROMPT},
                {"role": "user", "content": f"TRANSCRIPT:\n{transcript_text}"},
            ],
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or "{}"
        logger.info("Action items extraction complete.")

        return self._parse_response(raw)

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
    def _parse_response(raw_json: str) -> list[ActionItem]:
        """Parse the LLM JSON response into ActionItem objects."""
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            logger.warning("Failed to parse action items JSON; returning empty list.")
            return []

        items: list[ActionItem] = []
        for entry in data.get("action_items", []):
            try:
                item_type = ActionItemType(entry.get("type", "task"))
            except ValueError:
                item_type = ActionItemType.TASK

            items.append(
                ActionItem(
                    type=item_type,
                    description=entry.get("description", ""),
                    timestamp=entry.get("timestamp", ""),
                    priority=entry.get("priority", "medium"),
                )
            )

        return items
