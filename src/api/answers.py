"""Answer trace and portable Markdown export endpoints."""

import re

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select

from src.api.deps import require_user
from src.db.database import session_scope
from src.db.models import Answer, AnswerTrace

__all__ = ["router"]

router = APIRouter(prefix="/answers", tags=["answers"])


def _markdown_escape(value: object) -> str:
    """Keep provenance metadata from accidentally breaking Markdown tables."""
    return str(value if value is not None else "Unknown").replace("|", "\\|").replace("\\n", " ")


def _render_export(answer: Answer, traces: list[AnswerTrace]) -> str:
    """Render an answer and its persisted provenance without invoking generation."""
    trace_payloads = [trace.payload for trace in traces]
    latest = trace_payloads[-1] if trace_payloads else {}
    source_details: dict[str, dict[str, object]] = {}

    for payload in trace_payloads:
        for chunk in payload.get("chunks", []):
            source_id = chunk.get("source_id")
            if source_id is None:
                continue
            item = source_details.setdefault(str(source_id), {"quotes": [], "docs": []})
            doc = {
                "doc_id": chunk.get("doc_id"),
                "page_num": chunk.get("page_num"),
            }
            if doc not in item["docs"]:
                item["docs"].append(doc)
            chunk_text = chunk.get("text") or chunk.get("chunk_text")
            if chunk_text and chunk_text not in item["quotes"]:
                item["quotes"].append(chunk_text)

        for claim in payload.get("claims", []):
            for citation in claim.get("citations", []):
                source_id = citation.get("source_id")
                if source_id is None:
                    continue
                item = source_details.setdefault(str(source_id), {"quotes": [], "docs": []})
                quote = citation.get("quote")
                if quote and quote not in item["quotes"]:
                    item["quotes"].append(quote)
                for key in ("doc_id", "page_num"):
                    if citation.get(key) is not None:
                        doc = {
                            "doc_id": citation.get("doc_id"),
                            "page_num": citation.get("page_num"),
                        }
                        if doc not in item["docs"]:
                            item["docs"].append(doc)
                        break

    citation_ids = sorted(
        {match.group(1) for match in re.finditer(r"\\[SOURCE\\s+(\\d+)\\]", answer.answer)},
        key=int,
    )
    lines = [
        "# Verified answer export",
        "",
        "## Question",
        "",
        answer.query,
        "",
        "## Answer",
        "",
        answer.answer,
        "",
        "## Sources",
        "",
    ]

    for source_id in citation_ids:
        details = source_details.get(source_id, {"quotes": [], "docs": []})
        lines.extend([f"### [SOURCE {source_id}]", ""])
        docs = details.get("docs", [])
        if docs:
            for doc in docs:
                lines.append(
                    f"- Document: {_markdown_escape(doc.get('doc_id'))}; "
                    f"page: {_markdown_escape(doc.get('page_num'))}"
                )
        else:
            lines.append("- Document/page: Not recorded in trace")
        quotes = details.get("quotes", [])
        if quotes:
            lines.extend(["", "Quoted text:"])
            for quote in quotes:
                lines.extend(["", f"> {str(quote).replace(chr(10), chr(10) + '> ')}"])
        else:
            lines.extend(["", "> No verbatim quote was recorded for this citation."])
        lines.append("")

    verification = latest.get("verification") or {}
    raw_status = str(verification.get("status", "")).lower()
    if latest.get("abstained"):
        display_status = "abstained"
    elif raw_status in {"partial", "partially_supported", "mixed"}:
        display_status = "partial"
    elif raw_status in {"verified", "supported", "pass", "passed"}:
        display_status = "supported"
    elif raw_status in {"abstained", "abstain"}:
        display_status = "abstained"
    else:
        display_status = "partial" if raw_status else "abstained"

    lines.extend([
        "---",
        "",
        "## Verification",
        "",
        f"- Status: **{display_status}**",
        f"- Prompt version: **{_markdown_escape(latest.get('prompt_version'))}**",
        "",
        "_This export uses the verification trace saved with the answer. It does not run a new model check._",
        "",
    ])
    return "\\n".join(lines)


@router.get("/{answer_id}/trace")
def answer_trace(answer_id: int, user_id: int = Depends(require_user)) -> dict:
    """Provenance payload: chunks retrieved/cited, prompt version, model
    output (claims + quotes), verification verdicts, token usage."""
    with session_scope() as session:
        answer = session.get(Answer, answer_id)
        if answer is None or answer.user_id != user_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Answer not found"
            )
        traces = session.scalars(
            select(AnswerTrace)
            .where(AnswerTrace.answer_id == answer_id)
            .order_by(AnswerTrace.id)
        ).all()
        return {
            "answer": {
                "id": answer.id,
                "query": answer.query,
                "answer": answer.answer,
                "created_at": answer.created_at.isoformat(),
            },
            "trace": [trace.payload for trace in traces],
        }


@router.get("/{answer_id}/export.md", response_class=Response)
def export_answer_markdown(
    answer_id: int, user_id: int = Depends(require_user)
) -> Response:
    """Download a self-contained Markdown answer with its persisted citations."""
    with session_scope() as session:
        answer = session.get(Answer, answer_id)
        if answer is None or answer.user_id != user_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Answer not found"
            )
        traces = session.scalars(
            select(AnswerTrace)
            .where(AnswerTrace.answer_id == answer_id)
            .order_by(AnswerTrace.id)
        ).all()
        markdown = _render_export(answer, traces)
        return Response(
            content=markdown,
            media_type="text/markdown",
            headers={
                "Content-Disposition": f'attachment; filename="answer-{answer_id}.md"'
            },
        )
