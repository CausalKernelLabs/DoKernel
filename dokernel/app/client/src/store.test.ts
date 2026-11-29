import { describe, expect, it } from 'vitest';
import type { Answer, Api, Described } from './api';
import { createStore } from './store';

const described = (): Described => ({
  file: { name: 'plant.csv', path: '/tmp/plant.csv', rows: 3, columns: 3 },
  outcome: 'breakdowns', suppressed: [], treatment: null, value: null,
  columns: [
    { letter: 'A', name: 'heat', kind: 'cause', suppressed: false, decimals: 0, min: 40, max: 80, step: 1, mean: 60, sd: 8 },
    { letter: 'B', name: 'load', kind: 'cause', suppressed: false, decimals: 0, min: 100, max: 300, step: 2, mean: 200, sd: 30 },
    { letter: 'C', name: 'breakdowns', kind: 'outcome', suppressed: false, decimals: 1, min: 50, max: 70, step: 0.2, mean: 60, sd: 4 },
  ],
});

interface Asked {
  column: string;
  value: number;
  quick: boolean;
  rows: number[];
  answer: (extra?: Partial<Answer>) => void;
}

function world() {
  const asked: Asked[] = [];
  const calls: string[] = [];
  const current = described();
  const api: Api = {
    session: async () => structuredClone(current),
    rows: async (start) => ({ start, total: 3, rows: [[60, 200, 60.1], [62, 180, 61.0], [55, 240, 58.4]] }),
    influence: async () => ({ outcome: 'breakdowns', outcome_sd: 4, treatment: null, columns: [] }),
    set: (column, value, options = {}) =>
      new Promise<Answer>((resolve) => {
        const quick = !!options.quick;
        asked.push({
          column, value, quick, rows: options.rows ?? [],
          answer: (extra = {}) => resolve({
            column, letter: 'A', value, outcome: 'breakdowns', quick, restored: false, observed: 60, expected: 60 + value / 10, change: value / 10,
            band: quick ? null : [0, 1], curves: quick ? null : { x: [value], before: [1], after: [1] }, per_row: quick ? null : { '0': { before: 60, after: 61 } }, ...extra,
          }),
        });
      }),
    perRow: async (_column, _value, rows) => (calls.push(`perRow ${rows.join(',')}`), { per_row: Object.fromEntries(rows.map((r) => [String(r), { before: 1, after: 2 }])) }),
    explain: async (first, last) => (calls.push(`explain ${first}:${last}`), { first, last, outcome: 'breakdowns', rows: last - first + 1, baseline_rows: 2, baseline: 60, observed: 61, change: 1, rest: 0.2, columns: [] }),
    suppress: async (column) => (calls.push(`suppress ${column}`), current.suppressed.push(column), (current.columns.find((c) => c.name === column)!.suppressed = true)),
    restore: async (column) => void calls.push(`restore ${column}`),
    reset: async () => described(),
    upload: async () => described(),
    command: async () => ({ blocks: [], code: 0 }),
  };
  return { api, asked, calls, current };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

describe('the sheet store', () => {
  it('loads the table and selects its first cause', async () => {
    const { api } = world();
    const store = createStore(api);
    await store.load();
    expect(store.state.selected).toBe('heat');
    expect(store.state.rows.size).toBe(3);
    expect(store.state.answer).toBeNull();
    expect(store.outcome()?.name).toBe('breakdowns');
  });

  it('starts an intervention one deviation above the mean', async () => {
    const { api, asked } = world();
    const store = createStore(api);
    await store.load();
    const done = store.intervene();
    await settle();
    expect([asked[0].column, asked[0].value, asked[0].quick]).toEqual(['heat', 68, false]);
    asked[0].answer();
    await done;
    expect(store.state.answer?.expected).toBeCloseTo(66.8);
    expect(store.state.perRow).toEqual({ '0': { before: 60, after: 61 } });
    expect(store.state.working).toBe(0);
  });

  it('drops a late answer to an old question', async () => {
    const { api, asked } = world();
    const store = createStore(api);
    await store.load();
    store.state.described!.treatment = 'heat';
    const first = store.ask(61, false);
    const second = store.ask(70, false);
    await settle();
    asked[1].answer();
    await second;
    asked[0].answer();
    await first;
    expect(store.state.answer?.value).toBe(70);
    expect(store.state.value).toBe(70);
  });

  it('asks quickly while the slider moves, one question at a time, then in full', async () => {
    const { api, asked } = world();
    const store = createStore(api);
    await store.load();
    store.state.described!.treatment = 'heat';
    const full = store.ask(60, false);
    await settle();
    asked[0].answer();
    await full;

    const moving = store.dial(61, false);
    void store.dial(62, false);
    void store.dial(63, false);
    await settle();
    expect(asked.slice(1).map((a) => [a.value, a.quick])).toEqual([[61, true]]);
    asked[1].answer();
    await settle();
    expect(asked.slice(2).map((a) => [a.value, a.quick])).toEqual([[63, true]]);
    expect(store.state.stale).toBe(true);
    expect(store.state.answer?.curves?.x).toEqual([60]);
    asked[2].answer();
    await moving;

    const released = store.dial(63, true);
    await settle();
    expect([asked[3].value, asked[3].quick]).toEqual([63, false]);
    asked[3].answer();
    await released;
    expect(store.state.stale).toBe(false);
    expect(store.state.answer?.curves?.x).toEqual([63]);
  });

  it('fetches the outcome of rows that scroll into view', async () => {
    const { api, asked, calls } = world();
    const store = createStore(api);
    await store.load();
    store.state.described!.treatment = 'heat';
    const full = store.ask(65, false);
    await settle();
    asked[0].answer();
    await full;
    await store.show(0, 3);
    expect(calls).toEqual(['perRow 1,2']);
    expect(Object.keys(store.state.perRow).sort()).toEqual(['0', '1', '2']);
    await store.show(0, 3);
    expect(calls).toEqual(['perRow 1,2']);
  });

  it('asks again when a column is suppressed', async () => {
    const { api, asked, calls, current } = world();
    const store = createStore(api);
    await store.load();
    current.treatment = 'heat';
    store.state.described!.treatment = 'heat';
    store.state.value = 65;
    store.select('load');
    const toggled = store.toggleSuppress();
    await settle();
    await settle();
    expect(calls).toEqual(['suppress load']);
    asked[0].answer();
    await toggled;
    expect(store.column('load')?.suppressed).toBe(true);
    expect(asked[0].value).toBe(65);
  });

  it('explains the change in a range of rows, and follows the range', async () => {
    const { api, calls } = world();
    const store = createStore(api);
    await store.load();
    store.pick(2, 1);
    expect(store.state.range).toEqual([1, 2]);
    expect(store.state.onRows).toBe(true);
    await store.settle();
    expect(calls).toEqual([]);
    await store.toggleExplain();
    expect(calls).toEqual(['explain 1:2']);
    expect([store.state.explaining, store.state.shift?.first]).toEqual([true, 1]);
    store.pick(0, 9);
    expect(store.state.range).toEqual([0, 2]);
    await store.settle();
    await store.settle();
    expect(calls).toEqual(['explain 1:2', 'explain 0:2']);
    store.select('load');
    expect(store.state.onRows).toBe(false);
    await store.toggleSuppress();
    expect(calls).toEqual(['explain 1:2', 'explain 0:2', 'suppress load', 'explain 0:2']);
    await store.toggleExplain();
    expect([store.state.explaining, store.state.shift, store.state.range]).toEqual([false, null, [0, 2]]);
    store.release();
    expect(store.state.range).toBeNull();
  });

  it('drops a late answer about rows that are no longer the range', async () => {
    const { api } = world();
    const answers: (() => void)[] = [];
    api.explain = (first, last) => new Promise((resolve) => answers.push(() => resolve({ first, last, outcome: 'breakdowns' })));
    const store = createStore(api);
    await store.load();
    store.pick(0, 0);
    const one = store.toggleExplain();
    store.pick(1, 2);
    const two = store.settle();
    answers[1]();
    await two;
    answers[0]();
    await one;
    expect([store.state.shift?.first, store.state.shift?.last]).toEqual([1, 2]);
  });

  it('takes the mark off when the question cannot be asked', async () => {
    const { api } = world();
    api.explain = async () => { throw new Error('the server is older than this page'); };
    const store = createStore(api);
    await store.load();
    store.pick(0, 1);
    await store.toggleExplain();
    expect([store.state.explaining, store.state.shift, store.state.range, store.state.error]).toEqual([false, null, [0, 1], 'the server is older than this page']);
  });

  it('goes back to the intervention when a column is set', async () => {
    const { api, asked } = world();
    const store = createStore(api);
    await store.load();
    store.pick(0, 1);
    await store.toggleExplain();
    store.select('heat');
    const done = store.intervene();
    await settle();
    asked[0].answer();
    await done;
    expect([store.state.explaining, store.state.shift, store.state.described?.treatment]).toEqual([false, null, 'heat']);
  });

  it('keeps the reason when the server refuses', async () => {
    const { api } = world();
    api.influence = async () => { throw new Error('no file is open'); };
    const store = createStore(api);
    await store.load();
    expect(store.state.error).toBe('no file is open');
    expect(store.state.working).toBe(0);
  });
});
