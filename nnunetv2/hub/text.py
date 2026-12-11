"""Plain-text layout for what the hub prints for people (`info`, `predict`): sections with aligned fields, wrapped
to the terminal and never inside a word, so URLs stay whole. Bold only on a terminal, and not with NO_COLOR."""
import os
import shutil
import textwrap
from typing import Tuple


def terminal_style(stream) -> Tuple[bool, int]:
    """(bold, width) for text written to `stream`: bold only on a terminal without NO_COLOR, at most 99 columns."""
    bold = stream.isatty() and not os.environ.get('NO_COLOR')
    return bold, max(min(shutil.get_terminal_size((100, 24)).columns, 100) - 1, 40)


class Layout:
    def __init__(self, width: int = 100, bold: bool = False):
        self.width, self.bold = width, bold

    def b(self, s: str) -> str:
        return f'\033[1m{s}\033[0m' if self.bold else s

    def wrap(self, text, first: str = '', rest: str = None, strong: int = 0) -> str:
        """
        text after the prefix `first`, wrapped to width with the prefix `rest` (default: as wide as `first`), never
        inside a word (URLs stay whole); the first `strong` characters of text in bold.
        """
        rest = ' ' * len(first) if rest is None else rest
        text = '' if text is None else str(text)
        lines = textwrap.wrap(text, self.width, initial_indent=first, subsequent_indent=rest, break_long_words=False,
                              break_on_hyphens=False) or [first.rstrip()]
        n = min(strong, len(lines[0]) - len(first))
        if self.bold and n > 0:
            lines[0] = first + self.b(lines[0][len(first):len(first) + n]) + lines[0][len(first) + n:]
        return '\n'.join(lines)

    def field(self, key: str, value) -> str:
        return self.wrap(value, f'  {key:10s}  ')

    def heading(self, title: str, hint: str = '') -> str:
        return self.wrap(f'{title}  {hint}' if hint else title, '', '  ', strong=len(title))
