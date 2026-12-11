/* Client-side full-text search, match highlighting, and topic filtering for /posts/ */
(function () {
  var input = document.getElementById('writing-search');
  var items = Array.prototype.slice.call(document.querySelectorAll('.archive-list .post-item'));
  var buttons = Array.prototype.slice.call(document.querySelectorAll('.topic-filters [data-filter]'));
  var countEl = document.getElementById('result-count');
  var emptyEl = document.getElementById('no-results');
  var resetBtn = document.getElementById('reset-search');

  if (!items.length) return;

  var activeTopic = 'All';
  var indexLoaded = false;
  var indexLoading = false;

  function decodeHtml(str) {
    var txt = document.createElement('textarea');
    txt.innerHTML = str;
    return txt.value;
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function escapeRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  function highlightText(text, terms) {
    if (!terms.length) return escapeHtml(text);
    var sorted = terms.slice().sort(function (a, b) { return b.length - a.length; });
    var pattern = new RegExp('(' + sorted.map(escapeRegex).join('|') + ')', 'gi');
    return escapeHtml(text).replace(pattern, '<mark class="search-mark">$1</mark>');
  }

  function buildSnippet(body, terms) {
    var lower = body.toLowerCase();
    var firstIdx = -1;
    for (var i = 0; i < terms.length; i++) {
      var idx = lower.indexOf(terms[i]);
      if (idx !== -1 && (firstIdx === -1 || idx < firstIdx)) {
        firstIdx = idx;
      }
    }
    if (firstIdx === -1) return null;

    var start = Math.max(0, firstIdx - 70);
    var end = Math.min(body.length, firstIdx + 170);

    // Snap snippet boundaries to word edges where practical
    if (start > 0) {
      var spaceBefore = body.indexOf(' ', start);
      if (spaceBefore !== -1 && spaceBefore < firstIdx) start = spaceBefore + 1;
    }
    if (end < body.length) {
      var spaceAfter = body.lastIndexOf(' ', end);
      if (spaceAfter > firstIdx) end = spaceAfter;
    }

    var prefix = start > 0 ? '…' : '';
    var suffix = end < body.length ? '…' : '';
    return prefix + body.slice(start, end).trim() + suffix;
  }

  // Cache original plain text and URLs for each post item
  var entries = items.map(function (el) {
    var linkEl = el.querySelector('.post-link');
    var excerptEl = el.querySelector('.post-excerpt');
    var rawUrl = linkEl ? linkEl.getAttribute('href') || '' : '';
    return {
      el: el,
      linkEl: linkEl,
      excerptEl: excerptEl,
      url: rawUrl,
      tags: decodeHtml(el.dataset.tags || '').split('|').filter(Boolean),
      titleText: linkEl ? linkEl.textContent : '',
      excerptText: excerptEl ? excerptEl.textContent : '',
      baseSearch: (el.dataset.search || '').toLowerCase(),
      bodyText: '',
      bodyLower: ''
    };
  });

  function loadSearchIndex() {
    if (indexLoaded || indexLoading || !input) return;
    var url = input.dataset.searchUrl;
    if (!url) return;
    indexLoading = true;

    fetch(url)
      .then(function (res) {
        if (!res.ok) throw new Error('Failed to load search index');
        return res.json();
      })
      .then(function (docs) {
        var byUrl = Object.create(null);
        docs.forEach(function (doc) {
          if (doc && doc.url) byUrl[doc.url] = doc.content || '';
        });
        entries.forEach(function (entry) {
          var content = byUrl[entry.url];
          if (content) {
            entry.bodyText = content;
            entry.bodyLower = content.toLowerCase();
          }
        });
        indexLoaded = true;
        indexLoading = false;
        if (input && input.value.trim()) update();
      })
      .catch(function () {
        indexLoading = false;
      });
  }

  function update() {
    var query = (input ? input.value : '').trim().toLowerCase();
    var terms = query ? query.split(/\s+/).filter(Boolean) : [];
    var count = 0;

    entries.forEach(function (entry) {
      var topicMatch = activeTopic === 'All' || entry.tags.indexOf(activeTopic) !== -1;
      var haystack = entry.bodyLower ? (entry.baseSearch + ' ' + entry.bodyLower) : entry.baseSearch;
      var queryMatch = terms.every(function (term) { return haystack.indexOf(term) !== -1; });
      var visible = topicMatch && queryMatch;

      entry.el.hidden = !visible;
      if (!visible) return;
      count++;

      if (!terms.length) {
        if (entry.linkEl) entry.linkEl.textContent = entry.titleText;
        if (entry.excerptEl) entry.excerptEl.textContent = entry.excerptText;
        return;
      }

      if (entry.linkEl) {
        entry.linkEl.innerHTML = highlightText(entry.titleText, terms);
      }
      if (entry.excerptEl) {
        var excerptLower = entry.excerptText.toLowerCase();
        var titleLower = entry.titleText.toLowerCase();
        var matchedInHead = terms.some(function (t) {
          return titleLower.indexOf(t) !== -1 || excerptLower.indexOf(t) !== -1;
        });

        // If the match is only in the full body, show a contextual snippet around the body match
        if (!matchedInHead && entry.bodyText) {
          var snippet = buildSnippet(entry.bodyText, terms);
          if (snippet) {
            entry.excerptEl.innerHTML = highlightText(snippet, terms);
            return;
          }
        }
        entry.excerptEl.innerHTML = highlightText(entry.excerptText, terms);
      }
    });

    if (countEl) {
      countEl.textContent = count + (count === 1 ? ' post' : ' posts');
    }
    if (emptyEl) {
      emptyEl.hidden = count !== 0;
    }
    buttons.forEach(function (btn) {
      btn.setAttribute('aria-pressed', String(btn.dataset.filter === activeTopic));
    });
  }

  // Support optional URL query parameters (?topic=...&q=...)
  var params = new URLSearchParams(window.location.search);
  var initialTopic = params.get('topic');
  var initialQuery = params.get('q');
  if (initialTopic && buttons.some(function (b) { return b.dataset.filter === initialTopic; })) {
    activeTopic = initialTopic;
  }
  if (initialQuery && input) {
    input.value = initialQuery;
    loadSearchIndex();
  }

  if (input) {
    input.addEventListener('focus', loadSearchIndex, { once: true });
    input.addEventListener('input', function () {
      loadSearchIndex();
      update();
    });
    input.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') {
        if (input.value) {
          input.value = '';
          update();
        } else {
          input.blur();
        }
      }
    });
  }

  document.addEventListener('keydown', function (e) {
    if (!input || e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey) return;
    var tag = document.activeElement && document.activeElement.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || document.activeElement.isContentEditable) return;
    e.preventDefault();
    input.focus();
  });

  document.querySelectorAll('.archive-list .post-topic-tag[data-tag]').forEach(function (pill) {
    pill.addEventListener('click', function (e) {
      e.preventDefault();
      activeTopic = pill.dataset.tag || 'All';
      update();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  });

  buttons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      activeTopic = btn.dataset.filter || 'All';
      update();
    });
  });
  if (resetBtn) {
    resetBtn.addEventListener('click', function () {
      activeTopic = 'All';
      if (input) input.value = '';
      update();
      if (input) input.focus();
    });
  }

  update();
})();
