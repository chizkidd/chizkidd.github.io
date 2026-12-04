export function matchesArticle(article, query, topic) {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  return (topic === 'All' || article.topic === topic) && terms.every(term => article.search.toLowerCase().includes(term));
}
if (typeof document !== 'undefined') {
  const input = document.getElementById('writing-search');
  const items = [...document.querySelectorAll('.archive .writing-item')];
  const buttons = [...document.querySelectorAll('[data-filter]')];
  let topic = 'All';
  function update() {
    let count = 0;
    for (const item of items) {
      item.hidden = !matchesArticle({topic:item.dataset.topic || '', search:item.dataset.search || ''}, input?.value || '', topic);
      if (!item.hidden) count++;
    }
    const label = document.getElementById('result-count');
    if (label) label.textContent = `${count} ${count === 1 ? 'article' : 'articles'}`;
    const empty = document.getElementById('no-results');
    if (empty) empty.hidden = count !== 0;
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.filter === topic));
  }
  input?.addEventListener('input', update);
  buttons.forEach(button => button.addEventListener('click', () => {topic = button.dataset.filter || 'All'; update();}));
  document.getElementById('reset-search')?.addEventListener('click', () => {topic = 'All'; if (input) input.value = ''; update(); input?.focus();});
}
