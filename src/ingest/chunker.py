"""Heading-aware splitting that keeps display math intact."""
import hashlib
import re
from pydantic import BaseModel


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    section: str
    file_hash: str
    text: str


def _units(text: str):
    # Preserve display math as atomic units, including same-line delimiters.
    for part in re.split(r'(\$\$[\s\S]*?\$\$)', text):
        if not part:
            continue
        if part.startswith('$$') and part.endswith('$$'):
            yield part, True
        else:
            for paragraph in re.split(r'(\n\s*\n)', part):
                if paragraph:
                    yield paragraph, False


def _split(text: str, limit: int, overlap: int):
    current = ''
    for unit, atomic in _units(text):
        if not atomic and unit.strip() and len(unit) <= limit and current.strip() and len(current) + len(unit) > limit:
            yield current.strip()
            current = current[-overlap:] if overlap and chr(36) * 2 not in current[-overlap:] else ""
            if len(current) + len(unit) > limit:
                current = ''
        while unit:
            available = limit - len(current)
            if atomic and len(unit) > available and current.strip():
                yield current.strip()
                current = ''
                continue
            if atomic:
                current += unit
                unit = ''
            else:
                if available <= 0:
                    yield current.strip()
                    current = current[-overlap:] if overlap else ''
                    continue
                current += unit[:available]
                unit = unit[available:]
                if unit:
                    yield current.strip()
                    current = current[-overlap:] if overlap else ''
            if len(current) >= limit:
                yield current.strip()
                # Never carry an incomplete piece of a formula into another chunk.
                current = '' if atomic or '$$' in current[-overlap:] else current[-overlap:]
    if current.strip():
        yield current.strip()


def chunk_document(text: str, source: str, file_hash: str, limit: int = 600, overlap: int = 80) -> list[Chunk]:
    if limit <= 0 or not 0 <= overlap < limit:
        raise ValueError('invalid chunk size or overlap')
    sections = []
    section, lines, fence, math = '', [], None, False
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        marker = re.match(r'(`{3,}|~{3,})', stripped)
        heading = re.match(r'^ {0,3}(#{1,3})\s+(.+?)\s*#*\s*$', line.rstrip()) if not fence and not math else None
        if heading:
            if lines:
                sections.append((section, ''.join(lines)))
            section, lines = heading.group(2), [line]
        else:
            lines.append(line)
        if marker and not math:
            token = marker.group(1)
            if fence is None:
                fence = (token[0], len(token))
            elif token[0] == fence[0] and len(token) >= fence[1]:
                fence = None
        if fence is None and line.count('$$') % 2:
            math = not math
    if lines:
        sections.append((section, ''.join(lines)))
    doc_id = hashlib.sha256(source.encode()).hexdigest()
    chunks = []
    for section, body in sections:
        for piece in _split(body, limit, overlap):
            content = re.sub(r'(?m)^\s*#{1,3}\s+.*$', '', piece)
            if not re.search(r'[^\W_]', content, re.UNICODE):
                continue
            chunk_id = hashlib.sha256(f'{source}\0{file_hash}\0{len(chunks)}\0{piece}'.encode()).hexdigest()
            chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc_id, source=source, section=section, file_hash=file_hash, text=piece))
    return chunks


