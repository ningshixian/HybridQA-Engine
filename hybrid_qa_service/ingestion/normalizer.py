from __future__ import annotations

from hybrid_qa_service.core.models import BusinessRule, Document
from hybrid_qa_service.ingestion.events import EventOperation, KnowledgeEvent
from hybrid_qa_service.ingestion.qa_converter import QAJsonConverter


class KnowledgeNormalizer:
    """Converts raw source KnowledgeEvents into rule-enriched normalized events."""

    def __init__(
        self,
        converter: QAJsonConverter | None = None,
        *,
        contextual_header_enabled: bool = False,
        hype_enabled: bool = False,
    ) -> None:
        self.converter = converter or QAJsonConverter()
        self.contextual_header_enabled = contextual_header_enabled
        self.hype_enabled = hype_enabled

    def normalize_event(
        self,
        event: KnowledgeEvent,
        rules: list[BusinessRule] | None = None,
    ) -> list[KnowledgeEvent]:
        active_rules = [rule for rule in (rules or []) if rule.is_active]
        if event.operation in {EventOperation.DELETE, EventOperation.REBUILD}:
            return [event]

        documents = self.converter.convert_one(event.payload)
        for document in documents:
            self._apply_rules(document, active_rules)
            self._apply_ingestion_enrichment(document)
        return [
            KnowledgeEvent(
                doc_id=document.id,
                operation=EventOperation.UPSERT,
                payload=document.to_dict(),
                source=document.source,
                source_id=document.source_id or document.id,
                occurred_at=event.occurred_at,
            )
            for document in documents
        ]

    def _apply_ingestion_enrichment(self, document: Document) -> None:
        if self.contextual_header_enabled:
            header = f"[{document.topic}] "
            if not document.content.startswith(header):
                document.content = f"{header}{document.content}"
                document.metadata["contextual_header"] = document.topic
        if self.hype_enabled:
            hype_questions = [
                f"关于{document.topic}：{document.content}",
                f"{document.content} 具体怎么操作？",
            ]
            document.metadata["hypothetical_questions"] = hype_questions

    @staticmethod
    def _apply_rules(document: Document, rules: list[BusinessRule]) -> None:
        base_priority = int(document.metadata.get("priority", 0))
        rule_flags = list(document.metadata.get("rule_flags", []))
        for rule in rules:
            if rule.rule_type != "priority_boost":
                continue
            match_source = rule.config.get("source")
            if match_source and match_source != document.source:
                continue
            base_priority += int(rule.config.get("boost", 0))
            if rule.name not in rule_flags:
                rule_flags.append(rule.name)
        document.metadata["rule_flags"] = rule_flags
        document.metadata["priority"] = base_priority
