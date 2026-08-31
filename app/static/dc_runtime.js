/* Minimal runtime for the Lorekeeper design ("dc" preview format).
 * Runs the <x-dc> template + `class Component extends DCLogic` with reactivity,
 * {{ }} bindings, <sc-if>, <sc-for>, and on* event handlers — no build step, offline.
 * Replaces the design tool's support.js so the exact design runs in a real browser/WebView. */
(function () {
  var INST = null, ROOT = null, TPL = [];
  var EVT = {
    onClick: 'click', onInput: 'input', onChange: 'change', onSubmit: 'submit',
    onKeyDown: 'keydown', onKeyUp: 'keyup', onFocus: 'focus', onBlur: 'blur',
    onPointerDown: 'pointerdown', onPointerMove: 'pointermove', onPointerUp: 'pointerup',
    onMouseDown: 'mousedown', onMouseUp: 'mouseup', onTouchStart: 'touchstart'
  };

  window.DCLogic = function () {};
  window.DCLogic.prototype.setState = function (u) {
    var p = (typeof u === 'function') ? u(this.state) : u;
    this.state = Object.assign({}, this.state, p);
    schedule();
  };

  var pending = false;
  function schedule() { if (pending) return; pending = true; requestAnimationFrame(function () { pending = false; render(); }); }

  function methodsOf(obj) {
    var names = {}, p = Object.getPrototypeOf(obj);
    while (p && p !== Object.prototype) {
      Object.getOwnPropertyNames(p).forEach(function (n) { if (n !== 'constructor') names[n] = 1; });
      p = Object.getPrototypeOf(p);
    }
    return Object.keys(names);
  }

  function buildScope() {
    var s = {};
    Object.assign(s, INST.state || {});
    try { if (typeof INST.renderVals === 'function') Object.assign(s, INST.renderVals() || {}); } catch (e) {}
    methodsOf(INST).forEach(function (n) {
      if (typeof INST[n] === 'function' && !(n in s)) s[n] = INST[n].bind(INST);
    });
    return s;
  }

  var CACHE = {};
  function evalExpr(expr, scope) {
    var fn = CACHE[expr];
    if (!fn) {
      try { fn = new Function('$s', 'with($s){ return (' + expr + '); }'); }
      catch (e) { fn = function () { return undefined; }; }
      CACHE[expr] = fn;
    }
    try { return fn.call(INST, scope); } catch (e) { return undefined; }
  }
  function stripBraces(v) { var m = v && v.match(/^\s*\{\{([\s\S]*)\}\}\s*$/); return m ? m[1].trim() : v; }
  function interp(str, scope) {
    return str.replace(/\{\{([\s\S]*?)\}\}/g, function (_, e) { var v = evalExpr(e.trim(), scope); return (v == null || v === false) ? '' : String(v); });
  }

  // A stable-ish key for focus restore on inputs/textarea.
  function fkeyFor(node) {
    var oi = node.getAttribute('onInput') || node.getAttribute('oninput') || '';
    var ph = node.getAttribute('placeholder') || '';
    return (oi + '|' + ph).replace(/\s+/g, '');
  }

  function compile(node, scope, out) {
    if (node.nodeType === 3) {
      var t = node.nodeValue;
      out.appendChild(document.createTextNode(t.indexOf('{{') >= 0 ? interp(t, scope) : t));
      return;
    }
    if (node.nodeType !== 1) return;
    var tag = node.tagName.toLowerCase();
    if (tag === 'helmet') return;                 // styles already lifted to <head>
    if (tag === 'x-dc') { for (var i = 0; i < node.childNodes.length; i++) compile(node.childNodes[i], scope, out); return; }

    if (tag === 'sc-if') {
      var cond = stripBraces(node.getAttribute('value') || '');
      if (evalExpr(cond, scope)) for (var j = 0; j < node.childNodes.length; j++) compile(node.childNodes[j], scope, out);
      return;
    }
    if (tag === 'sc-for') {
      var list = evalExpr(stripBraces(node.getAttribute('list') || '[]'), scope) || [];
      var asN = node.getAttribute('as') || 'item';
      var idxN = node.getAttribute('index') || '$i';
      var k = 0;
      (Array.isArray(list) ? list : []).forEach(function (item) {
        var cs = Object.assign({}, scope); cs[asN] = item; cs[idxN] = k++;
        for (var m = 0; m < node.childNodes.length; m++) compile(node.childNodes[m], cs, out);
      });
      return;
    }

    var el = document.createElement(tag);
    for (var a = 0; a < node.attributes.length; a++) {
      var name = node.attributes[a].name, val = node.attributes[a].value;
      if (name.indexOf('hint-') === 0) continue;
      // HTML lowercases attribute names, so the design's onClick/onInput arrive as
      // onclick/oninput. Bind ANY on* attribute generically (onclick->click, etc.).
      if (name.length > 2 && name.slice(0, 2) === 'on') {
        (function (evName, expr) {
          var handler = evalExpr(stripBraces(expr), scope);
          if (typeof handler === 'function') el.addEventListener(evName, function (ev) { handler(ev); });
        })(EVT[name] || name.slice(2), val);
        continue;
      }
      el.setAttribute(name, val.indexOf('{{') >= 0 ? interp(val, scope) : val);
    }
    if (tag === 'input' || tag === 'textarea' || tag === 'select') el.dataset.fkey = fkeyFor(node);
    for (var c = 0; c < node.childNodes.length; c++) compile(node.childNodes[c], scope, el);
    out.appendChild(el);
  }

  var pendingRender = false;
  function isTextEntry(el) {
    if (!el) return false;
    if (el.tagName === 'TEXTAREA') return true;
    if (el.tagName === 'INPUT') {
      var t = (el.getAttribute('type') || 'text').toLowerCase();
      return t !== 'range' && t !== 'checkbox' && t !== 'radio' && t !== 'button' &&
             t !== 'submit' && t !== 'file' && t !== 'color';
    }
    return false;
  }
  function render() {
    // Don't rebuild the DOM while the user is typing in a text field. Recreating the focused
    // field on every keystroke breaks the mobile soft keyboard (dropped characters, stuck
    // auto-capitalize) and is janky. State is already current; we flush a render on blur.
    if (isTextEntry(document.activeElement)) { pendingRender = true; return; }
    pendingRender = false;
    var scope = buildScope();
    var frag = document.createDocumentFragment();
    for (var i = 0; i < TPL.length; i++) compile(TPL[i], scope, frag);
    // preserve focus + caret across the full re-render (so typing works)
    var act = document.activeElement, fkey = act && act.dataset && act.dataset.fkey;
    var ss = null, se = null;
    if (fkey) { try { ss = act.selectionStart; se = act.selectionEnd; } catch (e) {} }
    ROOT.replaceChildren(frag);
    if (fkey) {
      var again = ROOT.querySelector('[data-fkey="' + (window.CSS && CSS.escape ? CSS.escape(fkey) : fkey) + '"]');
      if (again) { again.focus(); if (ss != null) try { again.setSelectionRange(ss, se); } catch (e) {} }
    }
  }
  window.__dcRender = render;   // let wired code force a re-render after async data loads
  // When a text field loses focus, flush any render we deferred while typing.
  document.addEventListener('focusout', function () { if (pendingRender) schedule(); }, true);
  document.addEventListener('blur', function () { if (pendingRender) schedule(); }, true);

  function mount() {
    var xdc = document.querySelector('x-dc');
    if (!xdc || typeof Component === 'undefined') { setTimeout(mount, 20); return; }
    // lift <helmet> styles into <head>
    var helm = xdc.querySelector('helmet');
    if (helm) helm.querySelectorAll('style,link').forEach(function (s) { document.head.appendChild(s); });
    // capture the template (children of x-dc, minus helmet)
    TPL = [];
    for (var i = 0; i < xdc.childNodes.length; i++) {
      var n = xdc.childNodes[i];
      if (n.nodeType === 1 && n.tagName.toLowerCase() === 'helmet') continue;
      TPL.push(n.cloneNode(true));
    }
    ROOT = document.createElement('div');
    ROOT.style.cssText = 'display:flex;justify-content:center;align-items:center;height:100%;width:100%;';
    xdc.replaceWith(ROOT);
    INST = new Component();
    window.__dc = INST;
    if (typeof INST.componentDidMount === 'function') { try { INST.componentDidMount(); } catch (e) {} }
    render();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount);
  else mount();
})();
