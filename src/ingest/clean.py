"""Conservative Markdown cleaning for text retrieval."""
import re

IMAGE = re.compile(r'!\[[^\]]*\]\((?:[^()]|\([^()]*\))*\)')
TAGS = re.compile(r'</?(?:strong|em|br|p|div|center|span|img|a|font|code|b|i|u|s|del|sub|sup|small|pre|blockquote|ul|ol|li|table|thead|tbody|tr|th|td|h[1-6]|hr)\b(?:\s+[^<>]*?)?\s*/?>', re.I)


def clean_text(text: str) -> str:
    text = TAGS.sub('', IMAGE.sub('', text)).replace('\t', ' ')
    lines = text.splitlines()
    result = []
    fence = None
    math = False
    blanks = 0
    for line in lines:
        stripped = line.lstrip()
        marker = re.match(r'(`{3,}|~{3,})', stripped)
        protected = fence is not None or math
        if marker and not math:
            token = marker.group(1)
            if fence is None:
                fence = (token[0], len(token))
            elif token[0] == fence[0] and len(token) >= fence[1]:
                fence = None
            protected = True
        if fence is None and line.count('$$') % 2:
            math = not math
            protected = True
        if not line.strip() and not protected:
            blanks += 1
            if blanks > 1:
                continue
        else:
            blanks = 0
        result.append(line)
    return '\n'.join(result).strip()
