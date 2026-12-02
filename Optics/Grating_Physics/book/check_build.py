"""Check pilot scope, parsed dropdown maths, and public credential isolation."""
import json
from pathlib import Path
import re
import zipfile

import yaml
from pilot import ROOT, BUILD, PILOT, PAGES, toc_files, scan_public
from public_content import PUBLIC_NOTEBOOKS, check_readers, is_public_source


def walk(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


config = yaml.safe_load((ROOT / 'myst.yml').read_text(encoding='utf-8'))
check_readers(ROOT)
for path in (BUILD/'public-pilot').rglob('*'):
    if path.is_file() and '_build' not in path.relative_to(BUILD/'public-pilot').parts:
        assert is_public_source(path.relative_to(BUILD/'public-pilot')), ('Non-public staged source', path)
assert toc_files(config['project']['toc']) == PAGES
assert tuple(name for name in PAGES if Path(name).suffix == '.ipynb') == PILOT
assert 'server' not in config['project']['jupyter']
assert config['project']['jupyter']['binder'] == {
    'repo': 'ahariharan-hub/grating-physics-book', 'ref': 'main'}
assert config['project']['jupyter']['kernelName'] == 'python3'
content = BUILD / 'public-pilot/_build/site/content'
records = []
for path in content.glob('*.json'):
    page = json.loads(path.read_text(encoding='utf-8'))
    if 'mdast' not in page:
        continue
    details = [node for node in walk(page['mdast']) if node.get('type') == 'details']
    counts = [sum(node.get('type') in ('math', 'inlineMath') for node in walk(detail)) for detail in details]
    records.append(dict(page=path.name, dropdowns=len(details), dropdown_math_nodes=counts))
assert len(records) == len(PAGES), records
source_dropdowns = []
for name in PILOT:
    notebook = json.loads((ROOT / name).read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'markdown':
            assert '<details' not in ''.join(cell['source']).lower(), (
                name, 'Use native MyST dropdowns so Answer mathematics is parsed.')
            source_dropdowns.extend(re.findall(r'^:::\{dropdown\}[^\n]*\n(.*?)^:::\s*$',
                                               ''.join(cell['source']), re.M | re.S))
assert sum(item['dropdowns'] for item in records) == len(source_dropdowns)
assert sum(count > 0 for item in records for count in item['dropdown_math_nodes']) >= sum(
    '$' in source for source in source_dropdowns), 'A source math dropdown lost its parsed math.'
archives = list((BUILD / 'public-pilot/_build/html/_public').glob('*.zip'))
assert len(archives) == 2, [path.name for path in archives]
for path in archives:
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None, path.name
layout = {}
reader = None
style = config.get('site', {}).get('options', {}).get('style')
if style:
    html_root = BUILD / 'public-pilot/_build/html'
    css = (ROOT / style).read_bytes().replace(b'\r\n', b'\n')
    if (ROOT/'book/reader-release.json').is_file():
        from reader_layout import state
        reader = state(ROOT)
        assert style == 'book/reader.css'
        assert (html_root/'myst-theme.css').read_bytes().replace(b'\r\n',b'\n') == b'/* User Provided Stylesheet */\n\n'+css, 'Composed reading stylesheet missing or changed.'
    else:
        assert any(p.read_bytes().replace(b'\r\n', b'\n') == css for p in html_root.rglob('*.css')), 'Custom stylesheet missing from the built site.'
    homepage = (html_root / 'index.html').read_text(encoding='utf-8')
    assert 'textbook-hero' in homepage
    assert f'{len(PUBLIC_NOTEBOOKS)} notebooks' in homepage and 'Appendices and practical resources' in homepage
    if reader:
        assert 'Reading map' in homepage and 'learning-routes' in homepage
        for label in ('Start with the foundations', 'Open the Video Library', 'Browse interactive experiments'):
            assert label in homepage, ('Accepted learning route missing', label)
        for slug in ('video-library', 'interactive-experiments'):
            assert (html_root/slug/'index.html').is_file(), ('Missing reader route', slug)
    else:
        assert 'Explore the book' in homepage
        assert 'Begin with 0.0: Foundations of scalar optics' in homepage
    assert (html_root / 'foundations-of-scalar-optics/index.html').is_file(), 'Notebook 0.0 must remain accessible from the new homepage.'
    layout = dict(homepage='passed', nested_navigation='passed', custom_stylesheet='bundled')
scan_public(BUILD / 'public-pilot/_build/html')
verification_name = 'google1303afcb50127b73.html'
verification = BUILD / 'public-pilot/_build/html' / verification_name
assert verification.read_bytes() == b'google-site-verification: google1303afcb50127b73.html', 'Google verification file must be unchanged at the artifact root.'
output = dict(pilot_scope=f'{len(PAGES)} pages; {len(PILOT)} executed notebooks', dropdown_math=records, public_credentials='absent',
              downloadable_archives=len(archives), layout=layout, verification_file=verification_name,
              browser_visual_check='not covered by structural build validation')
(ROOT / 'book/build-validation.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
print(json.dumps(output, indent=2))
