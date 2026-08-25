(() => {
  const state = {
    operations: [],
    currentOp: null,
    gridA: null,
    gridB: null,
  };

  const els = {
    opSelect: document.getElementById('operation-select'),
    formula: document.getElementById('operation-formula'),
    gridAContainer: document.getElementById('grid-a'),
    gridBContainer: document.getElementById('grid-b'),
    operandBBlock: document.getElementById('operand-b-block'),
    operandBLabel: document.getElementById('operand-b-label'),
    bScalarToggleWrap: document.getElementById('b-scalar-toggle-wrap'),
    bScalarToggle: document.getElementById('b-scalar-toggle'),
    operandBScalar: document.getElementById('operand-b-scalar'),
    scalarInput: document.getElementById('scalar-input'),
    augmentedWrap: document.getElementById('augmented-toggle-wrap'),
    augmentedToggle: document.getElementById('augmented-toggle'),
    ordBlock: document.getElementById('ord-block'),
    angleBlock: document.getElementById('angle-block'),
    angleInput: document.getElementById('angle-input'),
    axisBlock: document.getElementById('axis-block'),
    symbolicBlock: document.getElementById('symbolic-block'),
    symbolicToggle: document.getElementById('symbolic-toggle'),
    computeBtn: document.getElementById('compute-btn'),
    resultTableBox: document.getElementById('result-table-box'),
    resultTable: document.getElementById('result-table'),
    resultMatlab: document.getElementById('result-matlab'),
    generatedCode: document.getElementById('generated-code'),
    copyBtn: document.getElementById('copy-btn'),
    helperCodeToggle: document.getElementById('helper-code-toggle'),
    helperCodeBlock: document.getElementById('helper-code-block'),
    helperCode: document.getElementById('helper-code'),
  };

  /**
   * Renders a scalar/vector/matrix as a bracket-style table, by parsing the
   * server's own MATLAB-form string (e.g. "[1/sqrt(14) 2/sqrt(14)]" or
   * "[1 0 0 | 1; 0 1 0 | 2]") rather than reformatting result_raw locally —
   * that guarantees the bracket table always matches the MATLAB box exactly,
   * including the symbolic sqrt/fraction form when that toggle is on.
   */
  function renderResultTable(matlabString, resultKind) {
    els.resultTable.innerHTML = '';
    const trimmed = matlabString.trim();

    if (resultKind !== 'matrix' && resultKind !== 'scalar') {
      els.resultTable.textContent = trimmed;
      return;
    }

    if (!trimmed.startsWith('[')) {
      const span = document.createElement('div');
      span.className = 'scalar-result';
      span.textContent = trimmed;
      els.resultTable.appendChild(span);
      return;
    }

    const inner = trimmed.slice(1, -1);
    const rows = inner.split(';').map((r) => r.trim().split(/\s+/).filter(Boolean));

    const wrap = document.createElement('div');
    wrap.className = 'bracket-matrix';
    const left = document.createElement('div');
    left.className = 'bracket left';
    const right = document.createElement('div');
    right.className = 'bracket right';

    const table = document.createElement('table');
    rows.forEach((tokens) => {
      const tr = document.createElement('tr');
      let afterBar = false;
      tokens.forEach((tok) => {
        if (tok === '|') {
          afterBar = true;
          return;
        }
        const td = document.createElement('td');
        if (afterBar) {
          td.className = 'aug-divider';
          afterBar = false;
        }
        td.textContent = tok;
        tr.appendChild(td);
      });
      table.appendChild(tr);
    });

    wrap.appendChild(left);
    wrap.appendChild(table);
    wrap.appendChild(right);
    els.resultTable.appendChild(wrap);
  }

  function currentSpec() {
    return state.operations.find((o) => o.id === state.currentOp) || null;
  }

  function bKind(spec) {
    if (spec.operand_b === 'scalar') return 'scalar';
    if (spec.operand_b === 'matrix_or_scalar') {
      return els.bScalarToggle.checked ? 'scalar' : 'matrix';
    }
    return 'matrix';
  }

  function updateVisibility() {
    const spec = currentSpec();
    if (!spec) return;

    const showB = spec.operand_b !== 'none';
    els.operandBBlock.hidden = !showB;

    const isToggle = spec.operand_b === 'matrix_or_scalar';
    const isScalarOnly = spec.operand_b === 'scalar';
    els.bScalarToggleWrap.hidden = !isToggle;

    const useScalar = isScalarOnly || (isToggle && els.bScalarToggle.checked);
    els.operandBScalar.hidden = !useScalar;
    els.gridBContainer.hidden = useScalar;

    if (isToggle) {
      els.operandBLabel.textContent = useScalar ? 'Constant c' : 'Matrix / vector B';
    } else if (isScalarOnly) {
      els.operandBLabel.textContent = 'Constant c';
    } else {
      els.operandBLabel.textContent = 'Vector / matrix B';
    }

    if (showB && !useScalar && !state.gridB) {
      state.gridB = new Grid(els.gridBContainer, { rows: 2, cols: 1 });
    }

    els.augmentedWrap.hidden = !spec.allow_augmented || spec.force_augmented;
    const isAugmented = spec.force_augmented || (spec.allow_augmented && els.augmentedToggle.checked);
    if (state.gridA) state.gridA.setAugmented(isAugmented);

    els.ordBlock.hidden = !spec.needs_ord;
    els.angleBlock.hidden = !spec.needs_angle;
    els.axisBlock.hidden = !spec.needs_axis;
    els.symbolicBlock.hidden = !spec.supports_symbolic_sqrt;
    els.formula.textContent = spec.formula || '';
  }

  async function loadOperations() {
    const res = await fetch('/api/operations');
    state.operations = await res.json();

    const groups = {};
    state.operations.forEach((op) => {
      (groups[op.group] = groups[op.group] || []).push(op);
    });

    els.opSelect.innerHTML = '';
    Object.entries(groups).forEach(([group, ops]) => {
      const optgroup = document.createElement('optgroup');
      optgroup.label = group;
      ops.forEach((op) => {
        const option = document.createElement('option');
        option.value = op.id;
        option.textContent = op.label;
        optgroup.appendChild(option);
      });
      els.opSelect.appendChild(optgroup);
    });

    state.currentOp = state.operations[0].id;
    updateVisibility();
  }

  async function compute() {
    const spec = currentSpec();
    if (!spec) return;

    const a = state.gridA.getValues();
    const kind = bKind(spec);
    let b = null;
    if (spec.operand_b === 'scalar' || (spec.operand_b === 'matrix_or_scalar' && kind === 'scalar')) {
      b = parseFloat(els.scalarInput.value);
      if (!Number.isFinite(b)) b = 0;
    } else if (spec.operand_b !== 'none') {
      b = state.gridB ? state.gridB.getValues() : null;
    }

    const ord = spec.needs_ord
      ? (document.querySelector('input[name="ord"]:checked') || {}).value
      : undefined;
    const angle = spec.needs_angle ? parseFloat(els.angleInput.value) || 0 : undefined;
    const axis = spec.needs_axis
      ? (document.querySelector('input[name="axis"]:checked') || {}).value
      : undefined;

    const body = {
      operation: spec.id,
      a,
      b,
      augmented: spec.force_augmented || (spec.allow_augmented ? els.augmentedToggle.checked : false),
      params: {
        b_kind: kind,
        ord,
        angle,
        axis,
        symbolic_sqrt: spec.supports_symbolic_sqrt ? els.symbolicToggle.checked : false,
      },
    };

    let data;
    try {
      const res = await fetch('/api/compute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      data = await res.json();
    } catch (err) {
      showError(`Error: ${err}`);
      return;
    }

    if (!data.ok) {
      showError(`Error: ${data.error}`);
      return;
    }

    els.resultTableBox.classList.remove('error');
    els.resultMatlab.classList.remove('error');
    els.resultMatlab.textContent = data.result_matlab;

    renderResultTable(data.result_matlab, data.result_kind);

    els.generatedCode.textContent = data.code;

    if (data.helper_code) {
      els.helperCodeToggle.hidden = false;
      els.helperCode.textContent = data.helper_code;
    } else {
      els.helperCodeToggle.hidden = true;
      els.helperCodeBlock.hidden = true;
      els.helperCode.textContent = '';
    }
  }

  function showError(message) {
    els.resultTableBox.classList.add('error');
    els.resultMatlab.classList.add('error');
    els.resultTable.innerHTML = '';
    els.resultTable.textContent = message;
    els.resultMatlab.textContent = message;
    els.helperCodeToggle.hidden = true;
    els.helperCodeBlock.hidden = true;
  }

  els.opSelect.addEventListener('change', (e) => {
    state.currentOp = e.target.value;
    updateVisibility();
  });
  els.bScalarToggle.addEventListener('change', updateVisibility);
  els.augmentedToggle.addEventListener('change', updateVisibility);
  els.computeBtn.addEventListener('click', compute);
  els.copyBtn.addEventListener('click', () => {
    navigator.clipboard.writeText(els.generatedCode.textContent);
  });
  els.helperCodeToggle.addEventListener('click', () => {
    const showing = !els.helperCodeBlock.hidden;
    els.helperCodeBlock.hidden = showing;
    els.helperCodeToggle.textContent = showing ? 'Show helper code' : 'Hide helper code';
  });

  state.gridA = new Grid(els.gridAContainer, { rows: 2, cols: 2 });
  loadOperations();
})();
