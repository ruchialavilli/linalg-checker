/**
 * Resizable spreadsheet-style matrix input. Drag the corner handle to add
 * or remove rows/columns (grid resize, not Excel-style autofill).
 */
class Grid {
  constructor(container, { rows = 2, cols = 2, minRows = 1, minCols = 1 } = {}) {
    this.container = container;
    this.rows = rows;
    this.cols = cols;
    this.minRows = minRows;
    this.minCols = minCols;
    this.augmented = false;
    this.values = Grid.zeros(rows, cols);
    this._render();
  }

  static zeros(rows, cols) {
    return Array.from({ length: rows }, () => Array.from({ length: cols }, () => 0));
  }

  setShape(rows, cols) {
    rows = Math.max(this.minRows, rows);
    cols = Math.max(this.minCols, cols);
    if (rows === this.rows && cols === this.cols) return;
    const next = Grid.zeros(rows, cols);
    for (let r = 0; r < Math.min(rows, this.rows); r++) {
      for (let c = 0; c < Math.min(cols, this.cols); c++) {
        next[r][c] = this.values[r][c];
      }
    }
    this.rows = rows;
    this.cols = cols;
    this.values = next;
    this._render();
  }

  setAugmented(flag) {
    this.augmented = flag;
    this._render();
  }

  getValues() {
    this._syncFromInputs();
    return this.values.map((row) => row.slice());
  }

  _syncFromInputs() {
    // Called both before a shape change (DOM still matches the old, larger
    // shape) and after (DOM already matches the new one) — guard against
    // indices that no longer exist in `this.values` instead of crashing.
    const inputs = this.container.querySelectorAll('input[data-r]');
    inputs.forEach((el) => {
      const r = parseInt(el.dataset.r, 10);
      const c = parseInt(el.dataset.c, 10);
      if (!this.values[r] || c >= this.values[r].length) return;
      const v = parseFloat(el.value);
      this.values[r][c] = Number.isFinite(v) ? v : 0;
    });
  }

  _render() {
    this._syncFromInputs();
    this.container.innerHTML = '';

    const table = document.createElement('table');
    table.className = 'matrix-grid';
    for (let r = 0; r < this.rows; r++) {
      const tr = document.createElement('tr');
      for (let c = 0; c < this.cols; c++) {
        const td = document.createElement('td');
        if (this.augmented && c === this.cols - 1 && this.cols > 1) {
          td.className = 'augmented-col';
        }
        const input = document.createElement('input');
        input.type = 'number';
        input.step = 'any';
        input.dataset.r = String(r);
        input.dataset.c = String(c);
        input.value = String(this.values[r][c]);
        input.addEventListener('keydown', (e) => this._handleArrowKey(e, r, c));
        td.appendChild(input);
        tr.appendChild(td);
      }
      table.appendChild(tr);
    }
    this.container.appendChild(table);

    const handle = document.createElement('div');
    handle.className = 'resize-handle';
    handle.title = 'Drag to resize';
    this.container.appendChild(handle);
    this._wireDrag(handle);
  }

  _handleArrowKey(e, r, c) {
    const deltas = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    const delta = deltas[e.key];
    if (!delta) return;
    const nr = r + delta[0];
    const nc = c + delta[1];
    if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) return;
    e.preventDefault();
    const target = this.container.querySelector(`input[data-r="${nr}"][data-c="${nc}"]`);
    if (target) {
      target.focus();
      target.select();
    }
  }

  _wireDrag(handle) {
    const CELL = 40; // must match --cell in style.css
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let startRows = 0;
    let startCols = 0;

    const onMove = (e) => {
      if (!dragging) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      const newCols = startCols + Math.round(dx / CELL);
      const newRows = startRows + Math.round(dy / CELL);
      this.setShape(newRows, newCols);
    };
    const onUp = () => {
      dragging = false;
      document.removeEventListener('mousemove', onMove);
      document.removeEventListener('mouseup', onUp);
    };

    handle.addEventListener('mousedown', (e) => {
      dragging = true;
      startX = e.clientX;
      startY = e.clientY;
      startRows = this.rows;
      startCols = this.cols;
      document.addEventListener('mousemove', onMove);
      document.addEventListener('mouseup', onUp);
      e.preventDefault();
    });
  }
}
