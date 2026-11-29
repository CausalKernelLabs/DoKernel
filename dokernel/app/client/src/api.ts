// The answers of the local server (dokernel/app/server.py). The shapes mirror dokernel/app/session.py and render.py.

export interface Column {
  letter: string;
  name: string;
  kind: 'cause' | 'outcome' | 'text';
  suppressed: boolean;
  decimals?: number;
  min?: number;
  max?: number;
  step?: number;
  mean?: number | null;
  sd?: number;
}

export interface Described {
  file: { name: string; path: string; rows: number; columns: number } | null;
  outcome: string | null;
  suppressed: string[];
  treatment: string | null;
  value: number | null;
  columns: Column[];
}

export type Cell = string | number | boolean | null;

export interface Rows {
  start: number;
  total: number;
  rows: Cell[][];
}

export interface Score {
  name: string;
  letter: string;
  state: 'ok' | 'off' | 'abstain';
  effect?: number;
  spread?: number;
  effect_sd?: number;
  spread_sd?: number;
  reason?: string;
}

export interface Influence {
  outcome: string;
  outcome_sd: number;
  treatment: string | null;
  columns: Score[];
}

export interface Curves {
  x: number[];
  before: number[];
  after: number[];
}

export type PerRow = Record<string, { before: number; after: number }>;

export interface Answer {
  column: string;
  letter: string;
  value: number;
  outcome: string;
  quick: boolean;
  restored: boolean;
  abstain?: string;
  observed?: number;
  expected?: number;
  change?: number;
  spread?: number;
  band?: [number, number] | null;
  rows_read?: number;
  left_out?: number;
  columns_read?: string[];
  curves?: Curves | null;
  per_row?: PerRow | null;
}

/** One column's part in a change of the outcome between the baseline rows and a range of rows. */
export interface Part {
  name: string;
  letter: string;
  state: 'ok' | 'off' | 'abstain';
  move?: number; // the column's own change: its mean in the range minus its mean in the baseline rows
  effect?: number; // what the model says that change does to the outcome
  spread?: number;
  share?: number; // effect as a share of the change of the outcome
  clipped?: boolean; // the change was larger than the model reads
  reason?: string;
}

export interface Explained {
  first: number;
  last: number;
  outcome: string;
  abstain?: string;
  rows?: number;
  baseline_rows?: number;
  rows_read?: number;
  left_out?: number;
  baseline?: number; // the mean of the outcome in the baseline rows
  observed?: number; // and in the range
  change?: number;
  relative?: number | null;
  noise?: number; // how far the two means differ by chance
  explained?: number;
  rest?: number;
  columns?: Part[];
}

export interface Span {
  text: string;
  style: string;
}

export interface InfluenceRow {
  letter: string;
  name: string;
  state: 'ok' | 'off' | 'abstain';
  treatment: boolean;
  at?: number;
  glyphs?: string;
  tone?: string;
  effect?: string;
  note?: string;
}

export type Block =
  | { type: 'line'; spans: Span[] }
  | { type: 'error'; message: string; hint: string | null }
  | { type: 'kv'; items: [string, Span[]][] }
  | { type: 'help'; rows: [string, string][] }
  | { type: 'panel'; title: string; tone: 'plain' | 'abstain'; lines: Span[][] }
  | { type: 'influence'; low: string; high: string; note: string; rows: InfluenceRow[] };

export interface Ran {
  blocks: Block[];
  code: number;
}

export class ApiError extends Error {}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError('The DoKernel server is not answering. Is dok serve still running?');
  }
  const payload = await response.json().catch(() => ({ error: `The server answered ${response.status}.` }));
  // A page that was built after the server started asks for an address the server does not have yet.
  if (response.status === 404 && path.startsWith('/api/')) throw new ApiError('The running dok serve is older than this page. Stop it with Ctrl+C and start it again.');
  if (!response.ok) throw new ApiError(payload.error || `The server answered ${response.status}.`);
  return payload as T;
}

const post = <T>(path: string, body: unknown) =>
  call<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export interface Api {
  session(): Promise<Described>;
  rows(start: number, count: number): Promise<Rows>;
  influence(): Promise<Influence>;
  set(column: string, value: number, options?: { quick?: boolean; rows?: number[] }): Promise<Answer>;
  perRow(column: string, value: number, rows: number[]): Promise<{ per_row: PerRow }>;
  explain(first: number, last: number): Promise<Explained>;
  suppress(column: string): Promise<unknown>;
  restore(column: string): Promise<unknown>;
  reset(): Promise<Described>;
  upload(file: File): Promise<Described>;
  command(line: string): Promise<Ran>;
}

export const api: Api = {
  session: () => call('/api/session'),
  rows: (start, count) => call(`/api/rows?start=${start}&count=${count}`),
  influence: () => call('/api/influence'),
  set: (column, value, options = {}) => post('/api/do', { column, value, quick: !!options.quick, rows: options.rows ?? [] }),
  perRow: (column, value, rows) => post('/api/rows-under', { column, value, rows }),
  explain: (first, last) => post('/api/explain', { first, last }),
  suppress: (column) => post('/api/suppress', { column }),
  restore: (column) => post('/api/restore', { column }),
  reset: () => post('/api/reset', {}),
  upload: (file) => call(`/api/upload?name=${encodeURIComponent(file.name)}`, { method: 'POST', headers: { 'Content-Type': 'text/csv' }, body: file }),
  command: (line) => post('/api/command', { line }),
};
