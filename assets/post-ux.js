/* Post reading-UX enhancements: reading progress bar, auto-TOC, copy-code buttons, and heading anchors */
(function () {
  var content = document.querySelector('.post-content');
  if (!content) return;

  // 1. Reading progress bar
  var progressBar = document.getElementById('reading-progress');
  if (progressBar) {
    var ticking = false;
    function updateProgress() {
      ticking = false;
      var rect = content.getBoundingClientRect();
      var total = content.offsetHeight - window.innerHeight;
      var pct = total > 0 ? Math.min(1, Math.max(0, -rect.top / total)) : 0;
      progressBar.style.transform = 'scaleX(' + pct + ')';
    }
    window.addEventListener('scroll', function () {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(updateProgress);
      }
    }, { passive: true });
    updateProgress();
  }

  // 2. Auto-generated collapsible TOC for long posts without a manual Table of Contents
  var headings = Array.prototype.slice.call(content.querySelectorAll('h2[id], h3[id]'));
  var hasManualToc = headings.some(function (h) {
    return /table of contents/i.test(h.textContent || '');
  });
  if (!hasManualToc && headings.length >= 10) {
    var details = document.createElement('details');
    details.className = 'auto-toc';
    var summary = document.createElement('summary');
    summary.textContent = 'On this page (' + headings.length + ' sections)';
    details.appendChild(summary);

    var list = document.createElement('ul');
    headings.forEach(function (h) {
      var li = document.createElement('li');
      if (h.tagName === 'H3') li.className = 'auto-toc-sub';
      var a = document.createElement('a');
      a.href = '#' + h.id;
      a.textContent = (h.textContent || '').trim();
      li.appendChild(a);
      list.appendChild(li);
    });
    details.appendChild(list);
    content.insertBefore(details, content.firstChild);
  }

  // 3. Copy button on fenced code blocks
  var blocks = content.querySelectorAll('pre');
  blocks.forEach(function (pre) {
    var code = pre.querySelector('code');
    if (!code) return;

    var wrapper = document.createElement('div');
    wrapper.className = 'code-block-wrap';
    pre.parentNode.insertBefore(wrapper, pre);
    wrapper.appendChild(pre);

    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-code-btn';
    btn.textContent = 'Copy';
    btn.setAttribute('aria-label', 'Copy code to clipboard');

    btn.addEventListener('click', function () {
      var text = code.innerText || code.textContent || '';
      if (!navigator.clipboard) return;
      navigator.clipboard.writeText(text).then(function () {
        btn.textContent = 'Copied';
        btn.classList.add('copied');
        setTimeout(function () {
          btn.textContent = 'Copy';
          btn.classList.remove('copied');
        }, 1600);
      });
    });

    wrapper.appendChild(btn);
  });

  // 4. Wrap tables in a scrollable container so wide tables never squish columns
  content.querySelectorAll('table').forEach(function (table) {
    if (table.parentNode && table.parentNode.classList && table.parentNode.classList.contains('table-wrap')) return;
    var wrap = document.createElement('div');
    wrap.className = 'table-wrap';
    table.parentNode.insertBefore(wrap, table);
    wrap.appendChild(table);
  });

  // 5. Code blocks and tables that scroll sideways can be reached and scrolled by keyboard
  var scrollers = Array.prototype.slice.call(content.querySelectorAll('.code-block-wrap > pre, .table-wrap'));
  function markScrollers() {
    scrollers.forEach(function (el) {
      if (el.scrollWidth > el.clientWidth) {
        el.setAttribute('tabindex', '0');
        el.setAttribute('role', 'group');
        el.setAttribute('aria-label', el.tagName === 'PRE' ? 'Code, scrolls sideways' : 'Table, scrolls sideways');
      } else {
        el.removeAttribute('tabindex');
        el.removeAttribute('role');
        el.removeAttribute('aria-label');
      }
    });
  }
  markScrollers();
  if (window.ResizeObserver) new ResizeObserver(markScrollers).observe(content);

  // 6. Hover '#' permalink anchors on h2/h3 headings with IDs
  headings.forEach(function (h) {
    if (h.querySelector('.heading-anchor')) return;
    var anchor = document.createElement('a');
    anchor.className = 'heading-anchor';
    anchor.href = '#' + h.id;
    anchor.textContent = '#';
    anchor.setAttribute('aria-label', 'Link to section ' + (h.textContent || '').trim());
    h.appendChild(anchor);
  });

  // 7. Lightweight click-to-zoom image lightbox
  var imgs = Array.prototype.slice.call(content.querySelectorAll('img'));
  if (imgs.length) {
    var overlay = null;
    var prevFocus = null;

    function closeLightbox() {
      if (!overlay) return;
      overlay.remove();
      overlay = null;
      document.body.style.overflow = '';
      if (prevFocus && typeof prevFocus.focus === 'function') prevFocus.focus();
      prevFocus = null;
    }

    function openLightbox(img) {
      closeLightbox();
      prevFocus = document.activeElement;
      overlay = document.createElement('div');
      overlay.className = 'img-lightbox';
      overlay.setAttribute('role', 'dialog');
      overlay.setAttribute('aria-modal', 'true');
      overlay.setAttribute('aria-label', img.alt || 'Zoomed image');

      var closeBtn = document.createElement('button');
      closeBtn.type = 'button';
      closeBtn.className = 'img-lightbox-close';
      closeBtn.setAttribute('aria-label', 'Close image preview');
      closeBtn.textContent = '×';

      var zoomed = document.createElement('img');
      zoomed.src = img.currentSrc || img.src;
      zoomed.alt = img.alt || '';

      overlay.appendChild(closeBtn);
      overlay.appendChild(zoomed);
      document.body.appendChild(overlay);
      document.body.style.overflow = 'hidden';
      closeBtn.focus();

      overlay.addEventListener('click', function (e) {
        if (e.target === overlay || e.target === closeBtn) closeLightbox();
      });
    }

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && overlay) closeLightbox();
    });

    imgs.forEach(function (img) {
      if (img.closest('a')) return;
      img.classList.add('zoomable-img');
      img.setAttribute('tabindex', '0');
      img.addEventListener('click', function () { openLightbox(img); });
      img.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          openLightbox(img);
        }
      });
    });
  }
})();
