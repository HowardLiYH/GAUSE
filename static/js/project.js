/* Progressive enhancement only; all research content is readable without JS. */
const slider = document.getElementById('batch-size');
function updateExample() {
  const n = Number(slider.value);
  document.getElementById('batch-value').textContent = String(n);
  const percentage = 100 * (1 - 0.5 ** n);
  document.getElementById('eligibility').textContent =
    (percentage > 99.9999 ? '>99.9999' : percentage.toFixed(n > 12 ? 4 : 2)) + '%';
}
slider.addEventListener('input', updateExample);
updateExample();
document.getElementById('copy-bibtex').addEventListener('click', async () => {
  const text = document.getElementById('bibtex').textContent;
  const status = document.getElementById('copy-status');
  try {
    await navigator.clipboard.writeText(text);
    status.textContent = 'BibTeX copied.';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(document.getElementById('bibtex'));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = 'Citation selected. Use your browser’s Copy command.';
  }
});
