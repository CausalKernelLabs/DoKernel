import type { Cell, Column } from './api';

export const MINUS = '−';

/** A number with its sign: +0.31, −0.42, 0.00. */
export function signed(value: number, places: number): string {
  const rounded = Number(value.toFixed(places));
  const sign = rounded > 0 ? '+' : rounded < 0 ? MINUS : '';
  return sign + Math.abs(rounded).toFixed(places);
}

/** How many decimals suit numbers of this size when the data does not say. */
export function places(...values: (number | null | undefined)[]): number {
  const size = Math.max(1e-9, ...values.filter((v): v is number => typeof v === 'number' && Number.isFinite(v)).map(Math.abs));
  return size >= 1000 ? 0 : size >= 100 ? 1 : size >= 1 ? 2 : 3;
}

export function direction(value: number, digits: number): 'up' | 'down' | 'flat' {
  const rounded = Number(value.toFixed(digits));
  return rounded > 0 ? 'up' : rounded < 0 ? 'down' : 'flat';
}

/** A cell of the table as the grid shows it. */
export function cellText(column: Column, value: Cell): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'number' && column.kind !== 'text') return value.toFixed(column.decimals ?? 2);
  return String(value);
}

export function fixed(column: Column, value: number): string {
  return value.toFixed(column.decimals ?? 2);
}

/** The range of a whole column, as a formula writes it: B:B. */
export function range(column: Pick<Column, 'letter'>): string {
  return `${column.letter}:${column.letter}`;
}

export const FIRST_ROW = 3; // the sheet number of the first data row: row 1 holds the names, row 2 the influence

/** A range of data rows by its sheet numbers: 4:9. */
export function rowsText(rows: [number, number]): string {
  return `${rows[0] + FIRST_ROW}:${rows[1] + FIRST_ROW}`;
}

/** The cells of one column in a range of data rows, as a formula writes them: D4:D9. */
export function cellsText(column: Pick<Column, 'letter'>, rows: [number, number]): string {
  return `${column.letter}${rows[0] + FIRST_ROW}:${column.letter}${rows[1] + FIRST_ROW}`;
}

/** A share as a whole percent: 61%, −32%. */
export function percent(share: number): string {
  const rounded = Math.round(share * 100);
  return `${rounded < 0 ? MINUS : ''}${Math.abs(rounded)}%`;
}

export function doExpr(column: Column, value: number): string {
  return `DO(${range(column)}, ${fixed(column, value)})`;
}

export interface FormulaState {
  selected: Column | null;
  outcome: Column | null;
  treatment: Column | null;
  value: number | null;
}

/** The text of the formula bar for the selected column. */
export function formula(state: FormulaState, spill = false): string {
  const { selected, outcome, treatment, value } = state;
  if (spill && outcome && treatment && value !== null) return `=EFFECT(${range(outcome)}, ${doExpr(treatment, value)})`;
  if (!selected) return '';
  if (selected.kind === 'text') return selected.name;
  if (selected.kind === 'outcome') return `=OUTCOME(${range(selected)})`;
  if (treatment && value !== null && selected.name === treatment.name) return `=${doExpr(treatment, value)}`;
  if (selected.suppressed) return `=SUPPRESS(${range(selected)})`;
  return outcome ? `=INFLUENCE(${range(selected)}, ${range(outcome)})` : '';
}

/** The value Intervene starts from: one standard deviation above the mean, on the column's own steps and inside its data. */
export function startValue(column: Column): number {
  const mean = column.mean ?? 0;
  const step = column.step || 1;
  const low = column.min ?? mean;
  const high = column.max ?? mean;
  const wanted = Math.min(high, mean + (column.sd ?? 0));
  const snapped = low + Math.round((wanted - low) / step) * step;
  return Number(Math.min(high, Math.max(low, snapped)).toFixed(6));
}

/** A closed SVG path for one distribution: masses over x, drawn w wide and h high above the baseline. */
export function areaPath(xs: number[], masses: number[], low: number, high: number, w: number, h: number, peak: number): string {
  if (!xs.length || high <= low || peak <= 0) return 'M0,0';
  const points = xs.map((x, k) => `${(((x - low) / (high - low)) * w).toFixed(1)},${(h - (h - 3) * (masses[k] / peak)).toFixed(1)}`);
  const first = (((xs[0] - low) / (high - low)) * w).toFixed(1);
  const last = (((xs[xs.length - 1] - low) / (high - low)) * w).toFixed(1);
  return `M${first},${h} L${points.join(' L')} L${last},${h} Z`;
}

/** A bell curve around `mu`, for the influence row: the mock's curve, on real numbers. */
export function bellPath(mu: number, sd: number, w: number, h: number, low: number, high: number): string {
  const width = Math.max(sd, (high - low) / 40);
  const peak = Math.min(1, ((high - low) / 23) / width);
  const points: string[] = [];
  for (let k = 0; k <= 48; k++) {
    const x = low + ((high - low) * k) / 48;
    const y = h - (h - 3) * peak * Math.exp(-0.5 * ((x - mu) / width) ** 2);
    points.push(`${((w * k) / 48).toFixed(1)},${y.toFixed(1)}`);
  }
  return `M0,${h} L${points.join(' L')} L${w},${h} Z`;
}

/** The shared axis of the influence row: wide enough for the largest effect and its spread. */
export function axisLimit(effects: { effect_sd?: number; spread_sd?: number; state: string }[]): number {
  const reach = Math.max(0, ...effects.filter((e) => e.state === 'ok').map((e) => Math.abs(e.effect_sd ?? 0) + (e.spread_sd ?? 0)));
  return [0.1, 0.2, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10].find((limit) => reach <= limit) ?? Math.ceil(reach);
}
