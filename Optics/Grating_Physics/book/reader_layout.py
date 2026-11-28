"""Production-safe reading presentation and exported-reader integrity.

No editorial catalogue, private report, renderer or approval-ledger dependency.
"""
import argparse
import hashlib
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
STATE = 'book/reader-release.json'
INIT_COMMENT = "/* The generated initialization cell precedes Markdown's repeated page title. */\n"
INIT_RULE = "article.article:has(.myst-jp-nb-block[id]) .myst-jp-nb-block[id^='browser-init-'] > details {\n  display: none;\n}\n"
SCOPED = ('video', 'library', 'context', 'learning')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def state(root=ROOT, *, publication=False):
    root = Path(root)
    path = root / STATE
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    require(set(data) == {'schema_version', 'mode', 'resource_ids', 'library_placement_ids', 'contextual_placement_ids', 'has_embeds', 'frame_exception_approved', 'files', 'route_sources', 'source_catalogue_sha256'}, 'Unexpected reader release fields')
    require(data.get('schema_version') == 1 and data.get('mode') in ('publication', 'review'), 'Invalid reader release state')
    require(type(data['has_embeds']) is bool and type(data['frame_exception_approved']) is bool, 'Approval flags must be booleans')
    for key in ('resource_ids', 'library_placement_ids', 'contextual_placement_ids'):
        require(isinstance(data[key], list) and len(data[key]) == len(set(data[key])) and all(isinstance(x, str) and re.fullmatch(r'[a-z0-9-]+', x) for x in data[key]), 'Invalid reader identifiers')
    require(not publication or data['mode'] == 'publication', 'Review candidate is not approved for public export/deployment')
    for name, expected in data['files'].items():
        from public_content import is_public_source
        relative = Path(name)
        require(is_public_source(relative) and isinstance(expected, str) and re.fullmatch('[0-9a-f]{64}', expected), 'Unsafe reader export path/hash')
        target = root / relative
        require(not target.is_symlink() and root.resolve() in target.resolve().parents, 'Reader export escaped its source root')
        require(target.is_file() and digest(target) == expected, 'Reader export is stale or modified: ' + name)
    require(all(route.startswith('/') and route.endswith('/') and source in data['files'] for route, source in data['route_sources'].items()), 'Invalid generated reader routes')
    if publication and data['has_embeds']:
        require(data['frame_exception_approved'], 'Separate security approval is required for embedded publication')
    return data


def components(profile, root=ROOT, *, media=True, scoped=None):
    root = Path(root)
    require(profile in ('binder', 'pyodide'), 'Unknown layout edition')
    base = (root/'assets/textbook.css').read_text(encoding='utf-8')
    layout = (root/'book/browser-layout.css').read_text(encoding='utf-8')
    initialization = INIT_COMMENT + INIT_RULE
    require(layout.count(initialization) == 1, 'Review changed initialization-cell presentation')
    parts = [('textbook', base)]
    if profile == 'pyodide':
        from pyodide_pilot import widget_stylesheet
        widgets = widget_stylesheet()
        require(widgets.startswith(base), 'Review changed Plotly stylesheet composition')
        parts.append(('plotly-widget', widgets[len(base):]))
    parts.append(('notebook-reading', layout.replace(initialization, '', 1)))
    if profile == 'pyodide':
        parts.append(('pyodide-initialization', initialization))
    for name in SCOPED:
        if not media and name in ('video', 'context'):
            continue
        path = Path(scoped)/f'{name}.css' if scoped else root/'book'/f'reader-{name}.css'
        parts.append((name, path.read_text(encoding='utf-8')))
    return parts


def stylesheet(profile, root=ROOT, *, media=True, scoped=None):
    return '\n'.join(f'/* Book component: {name} */\n{text}' for name, text in components(profile, root, media=media, scoped=scoped))


def adapt_binder_outline(html):
    from pyodide_assets import reading_outline
    changed = []
    for path in [*Path(html).glob('*.js'), *(Path(html)/'_assets').glob('*.js')]:
        before = path.read_text(encoding='utf-8')
        after, count = reading_outline(before)
        if count:
            require(count == 1, 'Unexpected repeated outline component')
            path.write_text(after, encoding='utf-8')
            changed.append(path.relative_to(html).as_posix())
    require(len(changed) == 1, 'Review changed theme outline before building the Binder reading layout')
    return changed


def policy(original, root=ROOT):
    data = state(root)
    if not data or not data['has_embeds'] or not data['frame_exception_approved']:
        return original
    require(original.count("frame-src 'self' blob:") == 1, 'Unexpected frame policy')
    return original.replace("frame-src 'self' blob:", "frame-src 'self' blob: https://www.youtube-nocookie.com", 1)


def localize_binder_assets(html, base):
    """Carry forward the accepted preview's verified static asset localization."""
    from pyodide_assets import SITE, verify
    manifest = verify()
    replacements = {}
    for name, entry in manifest['files'].items():
        if not name.startswith(('runtime/npm/', 'runtime/cdnjs/')) and name != 'runtime/require.min.js':
            continue
        target = Path(html)/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SITE/name, target)
        replacements[entry['source']] = base+'/'+name
    for path in Path(html).rglob('*'):
        if path.suffix in ('.html', '.js', '.json', '.css'):
            original = path.read_text(encoding='utf-8')
            text = original
            for old, new in replacements.items(): text = text.replace(old, new)
            if text != original: path.write_text(text, encoding='utf-8')


def finish(html, profile, base, root=ROOT):
    """Apply the accepted outline/player and edition-local source switches once."""
    data = state(root)
    if not data:
        return
    html = Path(html)
    if profile == 'binder':
        localize_binder_assets(html, base)
        adapt_binder_outline(html)
    global_base = base.removesuffix('/pyodide') if profile == 'pyodide' else base
    switches = {'https://ahariharan-hub.github.io/grating-physics-book/pyodide/': global_base+'/pyodide/',
                'https://ahariharan-hub.github.io/grating-physics-book/': global_base+'/'}
    if data['has_embeds']:
        shutil.copyfile(Path(root)/'book/video-player.js', html/'video-player.js')
    binder_meta = '<meta http-equiv="Content-Security-Policy" content="'+escape(policy("frame-src 'self' blob:", root), quote=True)+'">' if profile == 'binder' else ''
    for path in html.rglob('*'):
        if path.suffix not in ('.html', '.json'):
            continue
        text = path.read_text(encoding='utf-8')
        for old, new in switches.items():
            text = text.replace(old, new)
        if path.suffix == '.html':
            if profile == 'binder':
                text = text.replace('<head>', '<head>'+binder_meta, 1)
            if data['has_embeds']:
                script = f'<script defer src="{base}/video-player.js"></script>'
                require(script not in text, 'Duplicate player delivery')
                text = text.replace('</head>', script+'</head>', 1)
        path.write_text(text, encoding='utf-8')


class Stylesheets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'link' and attrs.get('rel') == 'stylesheet':
            self.hrefs.append(attrs.get('href', ''))


def audit(stage, profile, base, slugs, *, root=ROOT, source_style=None, media=True, scoped=None):
    import yaml
    stage = Path(stage)
    html = stage/'_build/html'
    if source_style is None:
        source_style = yaml.safe_load((stage/'myst.yml').read_text(encoding='utf-8'))['site']['options']['style']
    expected = stylesheet(profile, root, media=media, scoped=scoped)
    require((stage/source_style).read_text(encoding='utf-8') == expected, 'Staged reading stylesheet is stale/reordered')
    exported = (html/'myst-theme.css').read_text(encoding='utf-8')
    require(exported == '/* User Provided Stylesheet */\n\n'+expected, 'Packaged reading stylesheet changed')
    require(exported.count('Phase 1 textbook layer') == 1, 'Duplicate textbook layer')
    for marker in ('--book-reading-width: 56rem', '--book-reading-inset: 2rem', '--browser-navigation-width: 13rem',
                   "font-family: Georgia, 'Times New Roman', serif;", 'grid-column: body;',
                   ':not(:has(> .myst-jp-nb-block-spinner))', '.jp-OutputArea-output',
                   'max-inline-size: 100%;', '@media (max-width: 767px)', '@media print'):
        require(marker in exported, 'Missing accepted reading rule: '+marker)
    if profile == 'pyodide':
        require('.js-plotly-plot .plotly .main-svg {position:absolute' in exported and 'browser-init-' in exported, 'Missing Pyodide presentation')
        from pyodide_book import browser_bootstrap
        for name in ('5_1_Three_Dimensional_Orders_and_Conical_Diffraction.ipynb', '7_2_Interference_of_Diffraction_Orders_from_a_Grating.ipynb'):
            notebook = json.loads((stage/name).read_text(encoding='utf-8'))
            source = ''.join(notebook['cells'][0]['source'])
            require(source == browser_bootstrap(name, base), 'Browser numerical adapter changed')
            require(all(x in source for x in ('bookPerformRender', 'ResizeObserver', 'fonts.ready', 'conical-spatial')), 'Missing browser figure adapter')
    else:
        require('Plotly.js widget styles' not in exported and 'browser-init-' not in exported, 'Browser-only style leaked into Binder')
    pages = []
    for slug in dict.fromkeys(slugs):
        tags = Stylesheets()
        tags.feed((html/slug/'index.html').read_text(encoding='utf-8'))
        require(tags.hrefs.count(base+'/myst-theme.css') == 1 and tags.hrefs[-1] == base+'/myst-theme.css', 'Missing/duplicate/order-changed reader stylesheet: '+slug)
        require(all(h.startswith(base+'/') and (html/h[len(base)+1:]).is_file() for h in tags.hrefs), 'Stylesheet escaped edition')
        pages.append(slug or 'homepage')
    outline = [p.relative_to(html).as_posix() for p in [*html.glob('*.js'), *(html/'_assets').glob('*.js')] if '__bookOutlinePage' in p.read_text(encoding='utf-8')]
    require(len(outline) == 1, 'Missing native Contents adaptation')
    result = dict(components=[n for n,t in components(profile, root, media=media, scoped=scoped)], stylesheet_sha256=hashlib.sha256(exported.encode()).hexdigest(), pages_with_valid_stylesheets=pages, outline_assets=outline, computed_geometry='not measured; requires browser')
    (stage/'_build/layout-checks.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publication', action='store_true')
    args = parser.parse_args()
    require(state(publication=args.publication) is not None, 'No generated reader release manifest')
    print('Reader release state and generated content hashes verified.')
