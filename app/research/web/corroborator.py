from typing import List, Optional, Set
from app.core.config import settings
from app.core.observability import traceable
from app.documents.embedder import BgeM3Embedder
from app.rag.models import get_embedder
from app.memory.consolidation.jobs import cosine_similarity
from app.research.web.observability import WEB_METRICS
from app.research.web.schemas import StoredEvidenceCard


class WebCorroborator:
    """
    Embeds every EvidenceCard.claim with BAAI/bge-m3 and clusters claims by
    cosine > WEB_WORKER_CORROBORATION_COSINE (0.85).
    Marks `corroborated=True` and populates `corroborated_with` ONLY when
    a cluster has >=2 cards from >=2 distinct source domains.
    """

    def __init__(self, embedder: Optional[BgeM3Embedder] = None):
        self.embedder = embedder or get_embedder()

    @traceable(name="web:corroborate", run_type="chain")
    async def corroborate(
        self,
        cards: List[StoredEvidenceCard],
        cosine_threshold: float = settings.WEB_WORKER_CORROBORATION_COSINE,
    ) -> List[StoredEvidenceCard]:
        if not cards:
            return []

        claims = [c.claim for c in cards]
        dense_vecs = await self.embedder.aembed_texts(claims)
        for card, vec in zip(cards, dense_vecs):
            card.card_embedding = vec

        n = len(cards)
        visited: Set[int] = set()

        for i in range(n):
            if i in visited:
                continue
            cluster_indices = [i]
            visited.add(i)
            for j in range(i + 1, n):
                if j in visited:
                    continue
                sim = cosine_similarity(dense_vecs[i], dense_vecs[j])
                if sim > cosine_threshold:
                    cluster_indices.append(j)
                    visited.add(j)

            distinct_domains = {cards[idx].source_domain.lower() for idx in cluster_indices}
            if len(cluster_indices) >= 2 and len(distinct_domains) >= 2:
                cluster_ids = [cards[idx].card_id for idx in cluster_indices]
                for idx in cluster_indices:
                    cards[idx].corroborated = True
                    cards[idx].corroborated_with = [cid for cid in cluster_ids if cid != cards[idx].card_id]
            else:
                for idx in cluster_indices:
                    cards[idx].corroborated = False
                    cards[idx].corroborated_with = []

        WEB_METRICS.web_total_cards += len(cards)
        WEB_METRICS.web_corroborated_count += sum(1 for c in cards if c.corroborated)
        return cards
