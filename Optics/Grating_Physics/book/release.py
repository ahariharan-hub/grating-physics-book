"""Build and assemble Binder and browser-Python editions for GitHub Pages.

This command writes only ignored build artifacts. Source sync, Git commits,
pushes and Pages deployment are separate explicit publication operations.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import execution_cache
import pilot
import pyodide_assets
import pyodide_book
import reader_layout
from pyodide_validate import summarize, validate
from public_content import PUBLIC_NOTEBOOKS, PUBLIC_VERIFICATION_FILES

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '_build/release'
SITE = WORK / 'site'


def run(script, *args):
    subprocess.run([sys.executable, '-B', str(ROOT / 'book' / script), *args],
                   cwd=ROOT, check=True,
                   env=dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))


def assemble(binder, browser, destination=SITE, *, candidate=False):
    if (ROOT/'book/videos/catalogue.json').is_file() and not candidate:
        from reader_export import require_publication
        require_publication(ROOT)
    if (ROOT/reader_layout.STATE).is_file():
        reader_layout.state(ROOT, publication=not candidate)
    binder, browser, destination = map(lambda p: Path(p).resolve(),
                                       (binder, browser, destination))
    if destination != SITE.resolve() or ROOT.resolve() not in destination.parents:
        raise RuntimeError('Refusing an unexpected release output directory.')
    for source in (binder, browser):
        if not (source / 'index.html').is_file():
            raise RuntimeError('Missing completed edition: ' + str(source))
        if source == destination or destination in source.parents or source in destination.parents:
            raise RuntimeError('Release sources and output must be separate.')
        if any(p.is_symlink() for p in source.rglob('*')):
            raise RuntimeError('Pages artifacts must not contain symlinks.')
    if (binder / 'pyodide').exists():
        raise RuntimeError('The Binder artifact already contains a browser edition.')
    if destination.is_dir():
        shutil.rmtree(destination)
    shutil.copytree(binder, destination)
    shutil.copytree(browser, destination / 'pyodide')
    (destination / '.nojekyll').write_text('', encoding='utf-8')
    for name in PUBLIC_VERIFICATION_FILES:
        if (destination / name).read_bytes() != (ROOT / name).read_bytes():
            raise RuntimeError('Provider verification bytes changed: ' + name)
    pilot.scan_public(destination)
    report = dict(notebooks=len(PUBLIC_NOTEBOOKS), binder='/', browser='/pyodide/',
                  bytes=sum(p.stat().st_size for p in destination.rglob('*') if p.is_file()),
                  symlinks=False, credential_scan='passed', deployed=False, review_candidate=candidate)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'assembly.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('Both editions assembled: ' + str(destination), flush=True)
    return report


def build(base_url, wasm='all', *, candidate=False):
    base_url = base_url.rstrip('/')
    if base_url and (not base_url.startswith('/') or any(s in base_url for s in ('..', '?', '#', '://'))):
        raise ValueError('base-url must be an absolute URL path.')
    if (ROOT/'book/videos/catalogue.json').is_file():
        return build_private_candidate(base_url, wasm, candidate=candidate)
    reader = reader_layout.state(ROOT, publication=not candidate)
    if reader is None:
        raise RuntimeError('Prepare the validated approved reader export before a production build.')
    os.environ['BASE_URL'] = base_url
    # Keep the author's running preview separate from the deployment profile.
    authoring_cache = pyodide_book.WORK / 'native'
    pyodide_book.WORK = WORK / 'browser'
    pyodide_book.STAGE = pyodide_book.WORK / 'source'
    pyodide_book.HTML = pyodide_book.STAGE / '_build/html'
    if authoring_cache.is_dir() and not (pyodide_book.WORK / 'native').exists():
        shutil.copytree(authoring_cache, pyodide_book.WORK / 'native')
    private_tests = os.environ.get('GRATING_PRIVATE_TESTS_ROOT')
    private_root = Path(private_tests).resolve().parents[1] if private_tests else None
    if not execution_cache.valid(ROOT, private_root=private_root):
        run('pilot.py', 'execute')
        for check in ('solutions', 'boundary', 'propagation', 'scattering', 'orders', 'masks'):
            run('check_' + check + '.py')
        execution_cache.save(ROOT, private_root=private_root)
    if not (pyodide_assets.SITE / 'runtime-manifest.json').is_file():
        pyodide_assets.Builder().prepare()
    run('pilot.py', 'build')
    run('check_build.py')
    pyodide_book.build(base_url + '/pyodide')
    if wasm == 'all':
        # Reuse only receipts with identical code, helper and runtime inputs.
        existing = summarize(pyodide_book.STAGE)
        missing = [r['notebook'] for r in existing['results'] if not r.get('passed')]
        if missing and not validate(pyodide_book.STAGE, missing)['passed']:
            raise RuntimeError('Browser computation validation failed.')
        if not summarize(pyodide_book.STAGE)['passed']:
            raise RuntimeError('The full browser computation check is incomplete.')
    elif wasm == 'smoke':
        names = [n for n in PUBLIC_NOTEBOOKS if n.startswith(('0_2_', '5_1_', '7_1_', '7_2_', '7_3_', '8_1_', '9_3_'))]
        if not validate(pyodide_book.STAGE, names)['passed']:
            raise RuntimeError('Browser computation smoke check failed.')
    pyodide_book.check()
    result = assemble(ROOT / '_build/public-pilot/_build/html', pyodide_book.HTML, candidate=candidate)
    (WORK/'preview.json').write_text(json.dumps(dict(source=str(ROOT), site=str(SITE), base_url=base_url,
        candidate=candidate, publication_ready=not candidate and reader['mode']=='publication',
        blockers=['Review copy is not approved for publication'] if candidate else [], wasm=wasm), indent=2)+'\n', encoding='utf-8')
    return result


def build_private_candidate(base_url, wasm, *, candidate):
    """Use the existing builders on a derived reader root; never touch a checkout."""
    from reader_export import prepare, preflight
    source = prepare(ROOT, candidate=candidate)
    report = preflight(ROOT)
    work = ROOT/'_build'/('production-candidate' if candidate else 'release')
    work.mkdir(parents=True, exist_ok=True)
    caches = [
        (ROOT/'_build/executed', source/'_build/executed'),
        (ROOT/'_build/pyodide-book/native', source/'_build/pyodide-book/native'),
        (ROOT/'_build/pyodide-runtime/site', source/'_build/pyodide-runtime/site'),
        (ROOT/'_build/templates', source/'_build/templates'),
        (ROOT/'_build/public-pilot/_build/templates', source/'_build/public-pilot/_build/templates'),
        (ROOT/'_build/vl7-1a/wasm-inputs/wasm-validation', source/'_build/release/browser/wasm-validation')]
    for previous, target in caches:
        if previous.is_dir() and not target.exists():
            print('Seeding existing verified cache:', previous.relative_to(ROOT), flush=True)
            shutil.copytree(previous, target)
    command = [sys.executable, '-B', str(source/'book/release.py'), 'build', '--base-url', base_url, '--wasm', wasm]
    if candidate: command.append('--candidate')
    subprocess.run(command, cwd=source, check=True,
                   env=dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
                            GRATING_PRIVATE_TESTS_ROOT=str(ROOT/'supplement/tests')))
    site = work/'site'
    # The normal assembler is reused; its private/public destination guard is pinned.
    global WORK, SITE
    previous_work, previous_site = WORK, SITE
    try:
        WORK, SITE = work, site
        result = assemble(source/'_build/public-pilot/_build/html', source/'_build/release/browser/source/_build/html', site, candidate=candidate)
    finally:
        WORK, SITE = previous_work, previous_site
    metadata = dict(source=str(source), site=str(site), base_url=base_url, candidate=candidate,
                    publication_ready=report['ready'], blockers=report['blockers'], wasm=wasm)
    (work/'preview.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print('Local production '+('review candidate' if candidate else 'approved candidate')+': '+str(site), flush=True)
    print('Publication ready:', report['ready'], '; outstanding requirements:', len(report['blockers']), flush=True)
    return result


def serve(base_url, port, *, candidate=False):
    work = ROOT/'_build'/('production-candidate' if candidate else 'release')
    record = json.loads((work/'preview.json').read_text(encoding='utf-8'))
    site, source = Path(record['site']).resolve(), Path(record['source']).resolve()
    if ROOT/'_build' not in site.parents or (source != ROOT.resolve() and ROOT/'_build' not in source.parents):
        raise RuntimeError('Unexpected local production preview paths')
    if record['base_url'] != base_url:
        raise RuntimeError('Use the base URL recorded by the completed build')
    reader_layout.state(source, publication=not candidate)
    policies = {'binder':reader_layout.policy("frame-src 'self' blob:", source),
                'pyodide':reader_layout.policy(pyodide_assets.content_policy(), source)}
    class Handler(SimpleHTTPRequestHandler):
        extensions_map = dict(SimpleHTTPRequestHandler.extensions_map, **{'.wasm':'application/wasm', '.whl':'application/octet-stream'})
        def translate_path(self, path):
            pathname = urlsplit(path).path
            if not pathname.startswith(base_url+'/'): return str(work/'__outside_preview__')
            return super().translate_path(pathname[len(base_url):])
        def end_headers(self):
            edition = 'pyodide' if urlsplit(self.path).path.startswith(base_url+'/pyodide/') else 'binder'
            self.send_header('Content-Security-Policy', policies[edition])
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()
    from functools import partial
    print('Binder: http://127.0.0.1:'+str(port)+base_url+'/', flush=True)
    print('Pyodide: http://127.0.0.1:'+str(port)+base_url+'/pyodide/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), partial(Handler, directory=str(site))).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build', 'assemble', 'serve'))
    parser.add_argument('--base-url', default=os.environ.get('BASE_URL', ''))
    parser.add_argument('--wasm', choices=('all', 'smoke', 'skip'), default='all',
                        help='Use all for publication; narrower checks are for development only.')
    parser.add_argument('--candidate', action='store_true', help='Local full-scope review only; never publication approval or security bypass.')
    parser.add_argument('--port', type=int, default=3040)
    args = parser.parse_args()
    if args.command == 'build':
        build(args.base_url, args.wasm, candidate=args.candidate)
    elif args.command == 'serve':
        serve(args.base_url.rstrip('/'), args.port, candidate=args.candidate)
    else:
        assemble(ROOT / '_build/public-pilot/_build/html', WORK / 'browser/source/_build/html', candidate=args.candidate)
