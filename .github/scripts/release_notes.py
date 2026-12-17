"""
Prints the notes for the GitHub release of a version tag: that version's section of CHANGELOG.md.

    python .github/scripts/release_notes.py v2.9.0 > notes.md

GitHub shows every line break of release notes, so the lines of a paragraph are joined. Links to files of the repository
are relative in CHANGELOG.md; here they point to the file at the tag.
"""
import re
import sys

REPO = 'https://github.com/MIC-DKFZ/nnUNet'
REFERENCE = re.compile(r'^\[([^\]]+)\]: (\S+)\n?', re.M)  # [name]: target


def release_notes(changelog: str, tag: str) -> str:
    def absolute(url: str) -> str:
        return url if re.match(r'https?://', url) else f'{REPO}/blob/{tag}/{url}'

    references = dict(REFERENCE.findall(changelog))
    version = re.escape(tag.removeprefix('v'))
    section = re.search(rf'^## {version} \((\d{{4}}-\d\d-\d\d)\)\n(.*?)(?=^## |\Z)', REFERENCE.sub('', changelog),
                        re.M | re.S)
    if section is None:
        raise SystemExit(f'CHANGELOG.md has no section "## {tag.removeprefix("v")} (YYYY-MM-DD)"')

    lines = []
    for line in section[2].strip().split('\n'):
        starts_block = re.match(r'\s*([-*] |#|\||\d+\. )', line)
        if lines and lines[-1] and line.strip() and not starts_block and not lines[-1].startswith('#'):
            lines[-1] += ' ' + line.strip()
        else:
            lines.append(line.rstrip())
    notes = '\n'.join(lines)
    notes = re.sub(r'\[([^\]]+)\]\[([^\]]+)\]', lambda m: f'[{m[1]}]({references[m[2]]})', notes)
    return re.sub(r'\]\(([^)]+)\)', lambda m: f']({absolute(m[1])})', notes) + '\n'


if __name__ == '__main__':
    with open('CHANGELOG.md', encoding='utf-8') as f:
        print(release_notes(f.read(), sys.argv[1]), end='')
