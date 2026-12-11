/* Client-side search and topic filtering for /posts/ */
(function () {
  var input = document.getElementById('writing-search');
  var items = Array.prototype.slice.call(document.querySelectorAll('.archive-list .post-item'));
  var buttons = Array.prototype.slice.call(document.querySelectorAll('.topic-filters [data-filter]'));
  var countEl = document.getElementById('result-count');
  var emptyEl = document.getElementById('no-results');
  var resetBtn = document.getElementById('reset-search');

  if (!items.length) return;

  var activeTopic = 'All';

  function decodeHtml(str) {
    var txt = document.createElement('textarea');
    txt.innerHTML = str;
    return txt.value;
  }

  function update() {
    var query = (input ? input.value : '').trim().toLowerCase();
    var terms = query ? query.split(/\s+/) : [];
    var count = 0;

    items.forEach(function (item) {
      var itemTopic = decodeHtml(item.dataset.topic || '');
      var haystack = (item.dataset.search || '').toLowerCase();
      var topicMatch = activeTopic === 'All' || itemTopic === activeTopic;
      var queryMatch = terms.every(function (term) { return haystack.indexOf(term) !== -1; });
      var visible = topicMatch && queryMatch;
      item.hidden = !visible;
      if (visible) count++;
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
  }

  if (input) input.addEventListener('input', update);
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
