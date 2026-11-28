/* Framework-independent delegated activation. React/MyST light DOM is never
   rewritten: only a host's shadow root changes after explicit activation. */
(() => {
  if (window.__bookVideoInstalled) return;
  window.__bookVideoInstalled = true;
  const states = new WeakMap();
  let sequence = 0;
  function validatedURL(href) {
    const url = new URL(href);
    if (url.origin !== 'https://www.youtube-nocookie.com' || url.username || url.password ||
        url.hash || !/^\/embed\/[A-Za-z0-9_-]{11}$/.test(url.pathname)) throw Error('Unsupported video URL');
    for (const [key, value] of url.searchParams) {
      if (!['playsinline', 'start', 'end'].includes(key) || url.searchParams.getAll(key).length !== 1 ||
          !/^\d+$/.test(value) || !Number.isSafeInteger(Number(value))) throw Error('Unsafe player parameter');
    }
    if (url.searchParams.get('playsinline') !== '1' ||
        (url.searchParams.has('end') && Number(url.searchParams.get('end')) <= Number(url.searchParams.get('start') || 0))) {
      throw Error('Invalid playback range');
    }
    return url.href;
  }
  const css = `
    :host { display:block; color:var(--video-fg,#172a36); }
    * { box-sizing:border-box; }
    .screen { aspect-ratio:var(--video-ratio,16/9); min-height:202px;
      display:grid; place-items:center; background:var(--video-bg,#edf1f3);
      border:1px solid var(--video-border,#71828e); border-radius:.35rem; overflow:hidden; }
    iframe { width:100%; height:100%; min-height:200px; border:0; }
    button { font:inherit; cursor:pointer; color:inherit; background:var(--video-bg,#edf1f3);
      padding:.65rem .9rem; border:1px solid var(--video-border,#71828e); border-radius:.3rem; }
    button:focus-visible { outline:3px solid var(--video-focus,#007eae); outline-offset:3px; }
    p { font-size:.88rem; line-height:1.5; margin:.65rem 0; overflow-wrap:anywhere; }
  `;
  function notify(host, action) {
    host.dispatchEvent(new CustomEvent('book-video:change', {bubbles:true, detail:{action}}));
  }
  function activate(host, link) {
    const src = validatedURL(link.href);
    let state = states.get(host);
    if (state?.frame) { state.frame.focus(); return; }
    if (!state) {
      state = {root:host.shadowRoot || host.attachShadow({mode:'open'}),
        id:`book-video-${++sequence}`, title:link.textContent.replace(/^Load video:\s*/, ''), src};
      states.set(host, state);
    }
    function mount() {
      const style = document.createElement('style'); style.textContent = css;
      const screen = document.createElement('div'); screen.className = 'screen';
      const frame = document.createElement('iframe');
      frame.title = state.title;
      frame.allow = 'fullscreen; encrypted-media; picture-in-picture';
      frame.allowFullscreen = true;
      frame.referrerPolicy = 'strict-origin-when-cross-origin';
      frame.tabIndex = 0;
      const status = document.createElement('p');
      status.id = state.id + '-status'; status.setAttribute('role', 'status');
      status.textContent = 'Player requested. Playback may require another click. If blocked or unavailable, use the permanent source link below.';
      const close = document.createElement('button'); close.type = 'button';
      close.textContent = 'Close player'; close.setAttribute('aria-describedby', status.id);
      close.addEventListener('click', () => {
        state.frame = null;
        const reload = document.createElement('button'); reload.type = 'button';
        reload.textContent = 'Load video: ' + state.title;
        reload.setAttribute('aria-describedby', status.id);
        reload.addEventListener('click', mount);
        screen.replaceChildren(reload);
        status.textContent = 'Player closed. The source link remains available.';
        close.remove(); reload.focus(); notify(host, 'closed');
      });
      frame.addEventListener('error', () => {
        status.textContent = 'The player could not be loaded. Use the permanent source link below.';
      });
      // Never infer playback success from a cross-origin frame's load event.
      screen.append(frame);
      state.root.replaceChildren(style, screen, status, close);
      state.frame = frame;
      frame.src = state.src;
      frame.focus(); notify(host, 'requested');
    }
    mount();
  }
  function trigger(event) {
    if (event.type === 'click' && (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)) return;
    if (event.type === 'keydown' && event.key !== ' ') return;
    const link = event.target.closest?.('.video-player a');
    const host = link?.closest('.video-player');
    if (!host) return;
    try {
      validatedURL(link.href);
      event.preventDefault(); event.stopPropagation();
      activate(host, link);
    } catch {
      // Invalid/stale markup is never turned into a player; the original source
      // link outside this host remains available. No arbitrary HTML is consumed.
      event.preventDefault();
    }
  }
  document.addEventListener('click', trigger, true);
  document.addEventListener('keydown', trigger, true);
})();
