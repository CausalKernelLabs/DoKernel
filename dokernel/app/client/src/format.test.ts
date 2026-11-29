import { describe, expect, it } from 'vitest';
import type { Column } from './api';
import { FIRST_ROW, MINUS, areaPath, axisLimit, cellText, cellsText, direction, formula, percent, places, range, rowsText, signed, startValue } from './format';

const heat: Column = { letter: 'B', name: 'heat', kind: 'cause', suppressed: false, decimals: 0, min: 165, max: 195, step: 1, mean: 178.4, sd: 6.2 };
const load: Column = { letter: 'C', name: 'load', kind: 'cause', suppressed: true, decimals: 1, min: 8, max: 16, step: 0.5, mean: 12, sd: 1.5 };
const rate: Column = { letter: 'I', name: 'defect_rate', kind: 'outcome', suppressed: false, decimals: 1, min: 3, max: 7, step: 0.1, mean: 4.8, sd: 1 };
const lot: Column = { letter: 'A', name: 'lot', kind: 'text', suppressed: false };

describe('numbers', () => {
  it('carry their sign, with a real minus', () => {
    expect([signed(0.314, 2), signed(-0.42, 2), signed(0.004, 2), signed(-0.004, 2), signed(1.25, 1)]).toEqual(['+0.31', MINUS + '0.42', '0.00', '0.00', '+1.3']);
  });
  it('take decimals from their size', () => {
    expect([places(45.2, 47.5), places(0.031), places(4500), places(180), places(null, undefined)]).toEqual([2, 3, 0, 1, 3]);
  });
  it('have a direction only when they show one', () => {
    expect([direction(0.2, 1), direction(-0.2, 1), direction(0.04, 1)]).toEqual(['up', 'down', 'flat']);
  });
  it('show a cell as its column says', () => {
    expect([cellText(heat, 176), cellText(load, 12), cellText(lot, 'K3-0412'), cellText(heat, null)]).toEqual(['176', '12.0', 'K3-0412', '']);
  });
});

describe('formulas', () => {
  const state = { outcome: rate, treatment: heat, value: 186 };
  it('name the whole column', () => expect(range(heat)).toBe('B:B'));
  it('follow the selected column', () => {
    expect(formula({ ...state, selected: heat })).toBe('=DO(B:B, 186)');
    expect(formula({ ...state, selected: load })).toBe('=SUPPRESS(C:C)');
    expect(formula({ ...state, selected: { ...load, suppressed: false } })).toBe('=INFLUENCE(C:C, I:I)');
    expect(formula({ ...state, selected: rate })).toBe('=OUTCOME(I:I)');
    expect(formula({ ...state, selected: lot })).toBe('lot');
    expect(formula({ ...state, selected: rate }, true)).toBe('=EFFECT(I:I, DO(B:B, 186))');
    expect(formula({ outcome: rate, treatment: null, value: null, selected: heat })).toBe('=INFLUENCE(B:B, I:I)');
    expect(formula({ outcome: null, treatment: null, value: null, selected: null })).toBe('');
  });
});

describe('a range of rows', () => {
  it('is named by its numbers in the sheet', () => {
    expect([rowsText([1, 6]), cellsText(rate, [1, 6]), FIRST_ROW]).toEqual(['4:9', 'I4:I9', 3]);
  });
  it('gives each part of a change as a whole percent', () => {
    expect([percent(0.614), percent(-0.32), percent(-0.001)]).toEqual(['61%', MINUS + '32%', '0%']);
  });
});

describe('the value Intervene starts from', () => {
  it('is a step of the column, one deviation up, inside the data', () => {
    expect(startValue(heat)).toBe(185);
    expect(startValue(load)).toBe(13.5);
    expect(startValue({ ...heat, mean: 194, sd: 30 })).toBe(195);
  });
});

describe('curves', () => {
  it('close on the baseline and stay inside the plot', () => {
    const path = areaPath([0, 5, 10], [0, 2, 0], 0, 10, 300, 86, 2);
    expect(path.startsWith('M0.0,86 L0.0,86.0 L150.0,3.0')).toBe(true);
    expect(path.endsWith('L300.0,86 Z')).toBe(true);
    expect(areaPath([], [], 0, 1, 300, 86, 1)).toBe('M0,0');
  });
  it('share an axis wide enough for every column', () => {
    expect(axisLimit([{ state: 'ok', effect_sd: 0.42, spread_sd: 0.06 }, { state: 'off' }, { state: 'ok', effect_sd: -0.6, spread_sd: 0.05 }])).toBe(0.7);
    expect(axisLimit([])).toBe(0.1);
    expect(axisLimit([{ state: 'ok', effect_sd: 14, spread_sd: 0.4 }])).toBe(15);
  });
});
