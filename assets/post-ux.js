/* Subtle post reading-UX enhancements: copy-code buttons and heading anchor links */
(function () {
  var content = document.querySelector('.post-content');
  if (!content) return;

  // 1. Copy button on fenced code blocks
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

  // 2. Hover '#' permalink anchors on h2/h3 headings with IDs
  var headings = content.querySelectorAll('h2[id], h3[id]');
  headings.forEach(function (h) {
    if (h.querySelector('.heading-anchor')) return;
    var anchor = document.createElement('a');
    anchor.className = 'heading-anchor';
    anchor.href = '#' + h.id;
    anchor.textContent = '#';
    anchor.setAttribute('aria-label', 'Link to section ' + (h.textContent || '').trim());
    h.appendChild(anchor);
  });
})();
