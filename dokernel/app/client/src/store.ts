import { reactive } from 'vue';
import type { Answer, Api, Cell, Column, Described, Explained, Influence, PerRow } from './api';
import { startValue } from './format';

export const PAGE = 200; // rows fetched at once

export interface SheetState {
  described: Described | null;
  rows: Map<number, Cell[]>; // the rows loaded so far, by position in the table
  influence: Influence | null;
  answer: Answer | null; // the last answer shown
  stale: boolean; // a quick answer is shown: the curves and the row values belong to an older value
  perRow: PerRow; // each shown row's outcome under the intervention
  selected: string | null;
  spill: boolean; // the spill column is the selected one
  value: number | null; // the value the slider shows
  range: [number, number] | null; // the selected rows, first and last, by position in the table
  onRows: boolean; // the selection is that range of rows, not a column
  explaining: boolean; // the range is marked as the change to explain
  shift: Explained | null; // the last answer to that question
  working: number; // questions the model has not answered yet
  error: string | null;
}

export function createStore(api: Api) {
  const state = reactive<SheetState>({
    described: null, rows: new Map(), influence: null, answer: null, stale: false, perRow: {},
    selected: null, spill: false, value: null, range: null, onRows: false, explaining: false, shift: null, working: 0, error: null,
  });
  const pages = new Set<number>();
  let issued = 0; // questions asked
  let applied = 0; // the newest question whose answer is shown
  let quickOut = false; // a quick question is with the model
  let waiting: number | null = null; // the slider moved on while it was
  let shown: number[] = []; // positions of the rows on screen
  let explained = 0; // explain questions asked; a late answer to an older one is dropped

  const column = (name: string | null): Column | null => state.described?.columns.find((c) => c.name === name) ?? null;
  const treatment = () => column(state.described?.treatment ?? null);
  const outcome = () => column(state.described?.outcome ?? null);

  async function work<T>(job: () => Promise<T>): Promise<T | undefined> {
    state.working++;
    try {
      const result = await job();
      state.error = null;
      return result;
    } catch (error) {
      state.error = error instanceof Error ? error.message : String(error);
      return undefined;
    } finally {
      state.working--;
    }
  }

  async function loadRows(start: number): Promise<void> {
    const page = Math.floor(start / PAGE);
    if (pages.has(page) || !state.described?.file) return;
    pages.add(page);
    const part = await work(() => api.rows(page * PAGE, PAGE));
    if (!part) return void pages.delete(page);
    part.rows.forEach((row, k) => state.rows.set(part.start + k, row));
  }

  async function refresh(): Promise<void> {
    const described = await work(() => api.session());
    if (described) state.described = described;
  }

  async function score(): Promise<void> {
    if (!state.described?.file) return;
    const influence = await work(() => api.influence());
    if (influence) state.influence = influence;
  }

  async function load(): Promise<void> {
    pages.clear();
    state.rows.clear();
    Object.assign(state, { influence: null, answer: null, stale: false, perRow: {}, spill: false });
    release();
    await refresh();
    const described = state.described;
    if (!described?.file) return;
    state.selected = described.treatment ?? described.columns.find((c) => c.kind === 'cause')?.name ?? null;
    state.value = described.value;
    await Promise.all([loadRows(0), score()]);
    if (described.treatment && described.value !== null) await ask(described.value, false);
  }

  function apply(answer: Answer): void {
    if (answer.quick) {
      state.answer = { ...answer, curves: state.answer?.curves ?? null };
      state.stale = true;
      return;
    }
    state.answer = answer;
    state.stale = false;
    state.perRow = answer.per_row ?? {};
  }

  async function ask(value: number, quick: boolean): Promise<void> {
    const name = state.described?.treatment;
    if (!name) return;
    const mine = ++issued;
    state.value = value;
    const answer = await work(() => api.set(name, value, { quick, rows: quick ? [] : shown }));
    if (!answer || mine <= applied) return; // a newer answer is already shown
    applied = mine;
    apply(answer);
    if (answer.restored) await Promise.all([refresh(), score()]);
  }

  /** The slider: quick questions while it moves, one at a time, then the full question when it is let go. */
  async function dial(value: number, final: boolean): Promise<void> {
    state.value = value;
    if (final) {
      waiting = null;
      return ask(value, false);
    }
    if (quickOut) return void (waiting = value);
    quickOut = true;
    await ask(value, true);
    quickOut = false;
    if (waiting !== null && waiting !== value) {
      const next = waiting;
      waiting = null;
      await dial(next, false);
    }
    waiting = null;
  }

  function select(name: string | null, spill = false): void {
    state.selected = name;
    state.spill = spill;
    state.onRows = false;
  }

  /** The rows from one position to another become the selected range. */
  function pick(from: number, to: number): void {
    const total = state.described?.file?.rows ?? 0;
    if (!total) return;
    const first = Math.max(0, Math.min(from, to));
    const last = Math.min(total - 1, Math.max(from, to));
    state.onRows = true;
    state.spill = false;
    if (state.range?.[0] !== first || state.range[1] !== last) state.range = [first, last];
  }

  /** Asks why the outcome differs in the selected rows from all other rows. */
  async function explain(): Promise<void> {
    const rows = state.range;
    if (!rows) return;
    const mine = ++explained;
    state.explaining = true;
    const answer = await work(() => api.explain(rows[0], rows[1]));
    if (mine !== explained) return;
    if (answer) state.shift = answer;
    else unmark(); // the question could not be asked: the reason is shown, and the window does not stay on "Asking"
  }

  /** The range is final (the drag ended): a change that is being explained is asked again for the new rows. */
  async function settle(): Promise<void> {
    const rows = state.range;
    if (state.explaining && rows && (state.shift?.first !== rows[0] || state.shift.last !== rows[1])) await explain();
  }

  function unmark(): void {
    explained++;
    state.explaining = false;
    state.shift = null;
  }

  /** The toolbar command: marks the selected rows as the change to explain, or takes the mark off. */
  async function toggleExplain(): Promise<void> {
    if (state.explaining) unmark();
    else await explain();
  }

  /** Lets the range of rows go. */
  function release(): void {
    unmark();
    state.range = null;
    state.onRows = false;
  }

  async function intervene(): Promise<void> {
    const chosen = column(state.selected);
    if (!state.described || !chosen || chosen.kind !== 'cause') return;
    const kept = state.explaining && state.described.treatment === chosen.name ? state.value : null; // back to the column that was set before: its value stays
    unmark();
    state.described.treatment = chosen.name;
    chosen.suppressed = false;
    state.described.suppressed = state.described.suppressed.filter((name) => name !== chosen.name);
    state.answer = null;
    state.perRow = {};
    await ask(kept ?? startValue(chosen), false);
  }

  async function toggleSuppress(): Promise<void> {
    const chosen = column(state.selected);
    if (!chosen || chosen.kind !== 'cause' || (!state.explaining && chosen.name === state.described?.treatment)) return;
    await work(() => (chosen.suppressed ? api.restore(chosen.name) : api.suppress(chosen.name)));
    await Promise.all([refresh(), score()]);
    if (state.explaining) await explain();
    else if (state.described?.treatment && state.value !== null) await ask(state.value, false);
  }

  async function reset(): Promise<void> {
    const described = await work(() => api.reset());
    if (!described) return;
    Object.assign(state, { described, answer: null, stale: false, perRow: {}, value: null, spill: false });
    release();
    await score();
  }

  async function upload(file: File): Promise<void> {
    if (await work(() => api.upload(file))) await load();
  }

  /** The grid says which rows are on screen: their data is fetched, and under an intervention their outcome too. */
  async function show(first: number, count: number): Promise<void> {
    const total = state.described?.file?.rows ?? 0;
    const last = Math.min(total, first + count);
    shown = Array.from({ length: Math.max(0, last - first) }, (_, k) => first + k);
    for (let page = Math.floor(first / PAGE); page * PAGE < last; page++) void loadRows(page * PAGE);
    const name = state.described?.treatment;
    const value = state.value;
    const lacking = shown.filter((row) => !(String(row) in state.perRow));
    if (state.explaining || !name || value === null || state.stale || !state.answer || state.answer.abstain || !lacking.length) return;
    const more = await work(() => api.perRow(name, value, lacking));
    if (more && state.described?.treatment === name && state.value === value) state.perRow = { ...state.perRow, ...more.per_row };
  }

  return { state, column, treatment, outcome, load, ask, dial, select, pick, settle, release, explain, toggleExplain, intervene, toggleSuppress, reset, upload, show };
}

export type Store = ReturnType<typeof createStore>;
