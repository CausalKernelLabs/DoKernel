<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import type { Column, Part, Score } from '../api';
import { FIRST_ROW, axisLimit, cellText, fixed, places, signed } from '../format';
import type { Store } from '../store';
import PartBar from './PartBar.vue';
import Sparkline from './Sparkline.vue';

const props = defineProps<{ store: Store }>();
const state = props.store.state;

const ROW = 28; // height of a data row
const HEAD = 107; // the letters, the names and the influence row together
const OVER = 6; // rows drawn beyond each edge of the view

const scroller = ref<HTMLElement | null>(null);
const first = ref(0);
const count = ref(30);
let settle = 0;
let anchor: number | null = null; // the row where the range of rows began
let dragging = false; // a drag over the rows is in progress
let keyed = 0; // the timer that asks again after the keyboard changed the range
const byPointer = ref(false); // the range was last changed with the pointer: its row number shows no focus ring

const columns = computed<Column[]>(() => state.described?.columns ?? []);
const total = computed(() => state.described?.file?.rows ?? 0);
const explaining = computed(() => state.explaining && state.range !== null);
const treatment = computed(() => (explaining.value ? null : props.store.treatment())); // no column is set while a change is explained
const outcome = computed(() => props.store.outcome());
const spill = computed(() => treatment.value !== null);
const abstained = computed(() => !!state.answer?.abstain);
const template = computed(() => {
  const widths = columns.value.map((c) => (c.kind === 'text' ? 84 : 98));
  if (spill.value) widths.push(98);
  return {
    gridTemplateColumns: `36px ${widths.map((w) => `minmax(${w}px, 1fr)`).join(' ')}`,
    minWidth: `${36 + widths.reduce((a, b) => a + b, 0)}px`,
  };
});
const shown = computed(() => {
  const start = Math.max(0, first.value - OVER);
  const end = Math.min(total.value, first.value + count.value + OVER);
  return Array.from({ length: Math.max(0, end - start) }, (_, k) => start + k);
});
const above = computed(() => (shown.value.length ? shown.value[0] * ROW : 0));
const below = computed(() => (shown.value.length ? (total.value - shown.value[shown.value.length - 1] - 1) * ROW : 0));
const scores = computed(() => new Map<string, Score>((state.influence?.columns ?? []).map((s) => [s.name, s])));
const limit = computed(() => axisLimit(state.influence?.columns ?? []));
const digits = computed(() => outcome.value?.decimals ?? places(state.answer?.expected));
const parts = computed(() => new Map<string, Part>((state.shift?.columns ?? []).map((p) => [p.name, p])));
const reach = computed(() => Math.max(0, ...(state.shift?.columns ?? []).map((p) => Math.abs(p.effect ?? 0))));
const waits = computed(() => explaining.value && (!state.shift || state.shift.first !== state.range?.[0] || state.shift.last !== state.range?.[1]));

function measure(): void {
  const box = scroller.value;
  if (!box) return;
  first.value = Math.max(0, Math.floor(box.scrollTop / ROW));
  count.value = Math.max(1, Math.ceil((box.clientHeight - HEAD) / ROW) + 1);
  window.clearTimeout(settle);
  settle = window.setTimeout(() => void props.store.show(first.value, count.value), 160);
}

function tone(column: Column): string {
  if (column.name === treatment.value?.name) return 'is-do';
  if (column.suppressed) return 'is-off';
  if (column.kind === 'outcome') return 'is-y';
  if (column.kind === 'text') return 'is-text';
  return '';
}

function tag(column: Column): [string, string] | null {
  if (column.name === treatment.value?.name) return ['do', 'do'];
  if (column.suppressed) return ['off', 'off'];
  if (column.kind === 'outcome') return ['y', 'Y'];
  if (column.kind === 'text') return ['text', 'text'];
  return null;
}

const selected = (column: Column) => !state.spill && !state.onRows && column.name === state.selected;
const raw = (row: number, index: number) => state.rows.get(row)?.[index] ?? null;
const under = (row: number) => state.perRow[String(row)];
const move = (row: number) => signed(under(row).after - under(row).before, digits.value);
const inRange = (row: number) => state.range !== null && row >= state.range[0] && row <= state.range[1];
const band = (row: number) => (inRange(row) ? { 'rng-a': row === state.range![0], 'rng-b': row === state.range![1], 'in-rng': explaining.value } : null);

// ---------- A range of rows: a press takes one row, a drag or Shift with a press takes the rows between.

function rowAt(target: EventTarget | null, numbersOnly = false): number | null {
  const hit = target instanceof Element ? target.closest<HTMLElement>(numbersOnly ? '.rownum' : '[data-row]') : null;
  return hit ? Number(hit.dataset.row) : null;
}

function focusRow(row: number): void {
  scroller.value?.querySelector<HTMLElement>(`.rownum[data-row="${row}"]`)?.focus({ preventScroll: true });
}

function begin(row: number, extend: boolean): void {
  if (!(extend && state.range && anchor !== null)) anchor = row;
  props.store.pick(anchor, row);
}

function press(event: PointerEvent): void {
  const row = rowAt(event.target);
  if (row === null || event.button !== 0) return;
  dragging = true;
  byPointer.value = true;
  event.preventDefault(); // no text selection while the rows are dragged over
  try {
    (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
  } catch {
    // the drag works without it
  }
  begin(row, event.shiftKey);
  focusRow(row);
}

function drag(event: PointerEvent): void {
  if (!dragging || anchor === null) return;
  const box = scroller.value;
  if (box) {
    const edge = box.getBoundingClientRect();
    if (event.clientY > edge.bottom - ROW) box.scrollTop += ROW;
    else if (event.clientY < edge.top + HEAD + ROW / 2) box.scrollTop -= ROW;
  }
  const row = rowAt(document.elementFromPoint(event.clientX, event.clientY));
  if (row !== null) props.store.pick(anchor, row);
}

function drop(): void {
  if (!dragging) return;
  dragging = false;
  void props.store.settle();
}

/** Enter or Space on a row number. A press of the pointer is handled by press(). */
function tap(event: MouseEvent): void {
  const row = rowAt(event.target, true);
  if (row === null || event.detail !== 0) return;
  begin(row, event.shiftKey);
  void props.store.settle();
}

/** On a row number: the arrows move, Shift with an arrow makes the range longer or shorter, Escape lets the range go. */
function key(event: KeyboardEvent): void {
  const row = rowAt(event.target, true);
  if (row === null) return;
  byPointer.value = false;
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    const to = Math.max(0, Math.min(total.value - 1, row + (event.key === 'ArrowDown' ? 1 : -1)));
    event.preventDefault();
    if (event.shiftKey) {
      if (!state.range || anchor === null) anchor = row;
      props.store.pick(anchor, to);
      window.clearTimeout(keyed);
      keyed = window.setTimeout(() => void props.store.settle(), 300);
    }
    void nextTick(() => focusRow(to));
  } else if (event.key === 'Escape' && state.range) {
    anchor = null;
    props.store.release();
  }
}

onMounted(() => {
  measure();
  window.addEventListener('resize', measure);
});
onBeforeUnmount(() => window.removeEventListener('resize', measure));
watch(() => [state.described?.file?.path, total.value], () => void nextTick(measure));
watch(() => [state.answer, state.stale], () => void props.store.show(first.value, count.value));
</script>

<template>
  <div ref="scroller" class="scroll" @scroll.passive="measure">
    <div
      class="grid" :style="template" :class="{ 'is-stale': state.stale, 'is-wait': waits, 'by-pointer': byPointer }"
      @pointerdown="press" @pointermove="drag" @pointerup="drop" @pointercancel="drop" @click="tap" @keydown="key"
    >
      <div class="corner"></div>
      <button
        v-for="column in columns" :key="`l-${column.name}`" class="letter" :aria-pressed="selected(column)"
        :aria-label="`Select column ${column.letter}, ${column.name}`" @click="store.select(column.name)"
      >
        <span>{{ column.letter }}</span><span v-if="tag(column)" class="tag" :class="tag(column)![0]">{{ tag(column)![1] }}</span>
      </button>
      <button v-if="spill" class="letter" :aria-pressed="state.spill" aria-label="Select the expected outcome" @click="store.select(state.selected, true)">
        <span>fx</span><span class="tag fx">fx</span>
      </button>

      <div class="c n h">1</div>
      <div
        v-for="column in columns" :key="`n-${column.name}`" class="c h"
        :class="[tone(column), { 'is-sel': selected(column), 'fg-do': column.name === treatment?.name, 'fg-y': column.kind === 'outcome', 'fg-off strike': column.suppressed && column.name !== treatment?.name }]"
        :title="column.name"
      >{{ column.name }}</div>
      <div v-if="spill" class="c h is-fx fg-fx" :class="{ 'is-sel': state.spill }">expected</div>

      <div class="sp n">2</div>
      <template v-for="(column, index) in columns" :key="`s-${column.name}`">
        <template v-if="explaining">
          <div v-if="column.kind === 'outcome' && state.shift?.abstain && !waits" class="sp b is-abst fg-ink" :class="{ 'is-sel': selected(column) }" :title="state.shift.abstain">#ABSTAIN</div>
          <div v-else-if="column.kind === 'outcome'" class="sp b fg-y" :class="[tone(column), { 'is-sel': selected(column) }]">{{ state.shift?.change === undefined ? '…' : signed(state.shift.change, digits) }}</div>
          <div v-else-if="column.kind === 'text'" class="sp" :class="[tone(column), { 'is-sel': selected(column) }]">{{ index === 0 ? 'shift' : '' }}</div>
          <div v-else-if="column.suppressed" class="sp is-off" :class="{ 'is-sel': selected(column) }">off</div>
          <div v-else-if="parts.get(column.name)?.state === 'ok'" class="sp spark" :class="[tone(column), { 'is-sel': selected(column) }]">
            <PartBar :name="column.name" :outcome="outcome?.name ?? ''" :effect="parts.get(column.name)!.effect ?? 0" :reach="reach" :digits="digits" />
          </div>
          <div v-else-if="parts.get(column.name)?.state === 'abstain'" class="sp b is-abst fg-ink" :class="{ 'is-sel': selected(column) }" :title="parts.get(column.name)!.reason">#ABSTAIN</div>
          <div v-else class="sp" :class="[tone(column), { 'is-sel': selected(column) }]">{{ state.shift?.abstain ? '' : '…' }}</div>
        </template>
        <template v-else>
          <div v-if="column.kind === 'outcome'" class="sp b fg-y" :class="[tone(column), { 'is-sel': selected(column) }]">outcome</div>
          <div v-else-if="column.kind === 'text'" class="sp" :class="[tone(column), { 'is-sel': selected(column) }]">{{ index === 0 ? 'influence' : '' }}</div>
          <div v-else-if="column.suppressed" class="sp is-off" :class="{ 'is-sel': selected(column) }">off</div>
          <div v-else-if="scores.get(column.name)?.state === 'ok'" class="sp spark" :class="[tone(column), { 'is-sel': selected(column) }]">
            <Sparkline :name="column.name" :outcome="outcome?.name ?? ''" :effect="scores.get(column.name)!.effect_sd!" :spread="scores.get(column.name)!.spread_sd!" :limit="limit" />
          </div>
          <div v-else-if="scores.get(column.name)?.state === 'abstain'" class="sp b is-abst fg-ink" :class="{ 'is-sel': selected(column) }" :title="scores.get(column.name)!.reason">#ABSTAIN</div>
          <div v-else class="sp" :class="[tone(column), { 'is-sel': selected(column) }]">…</div>
        </template>
      </template>
      <template v-if="spill">
        <div v-if="abstained" class="sp b is-abst fg-ink" :class="{ 'is-sel': state.spill }">#ABSTAIN</div>
        <div v-else class="sp b is-fx fg-fx" :class="{ 'is-sel': state.spill }">{{ state.answer?.change === undefined ? '…' : signed(state.answer.change, digits) }}</div>
      </template>

      <div v-if="above" class="gap" :style="{ height: `${above}px` }"></div>
      <template v-for="row in shown" :key="row">
        <button class="c n rownum" :data-row="row" :aria-pressed="inRange(row)" :aria-label="`Select row ${row + FIRST_ROW}`">{{ row + FIRST_ROW }}</button>
        <template v-for="(column, index) in columns" :key="column.name">
          <div
            v-if="column.name === treatment?.name && state.value !== null" class="c b sb is-do fg-do" :data-row="row"
            :class="[band(row), { 'is-sel': selected(column), 'is-end': row === total - 1 }]"
          >
            <span class="aux strike">{{ cellText(column, raw(row, index)) }}</span><span>{{ fixed(column, state.value) }}</span><span class="tri" aria-hidden="true"></span>
          </div>
          <div
            v-else class="c" :data-row="row"
            :class="[tone(column), band(row), { l: column.kind === 'text', 'fg-off': column.suppressed, 'b fg-y': column.kind === 'outcome', 'is-sel': selected(column), 'is-end': row === total - 1 }]"
          ><span class="aux"></span><span>{{ cellText(column, raw(row, index)) }}</span></div>
        </template>
        <template v-if="spill">
          <div v-if="abstained" class="c b sb is-abst" :data-row="row" :class="[band(row), { 'is-sel': state.spill, 'is-end': row === total - 1 }]"><span class="aux"></span><span>#ABSTAIN</span></div>
          <div v-else-if="under(row)" class="c b sb is-fx fg-fx" :data-row="row" :class="[band(row), { 'is-sel': state.spill, 'is-end': row === total - 1 }]">
            <span class="aux" :class="move(row).startsWith('+') ? 'fg-up' : move(row).startsWith('0') ? '' : 'fg-down'">{{ move(row) }}</span><span>{{ under(row).after.toFixed(digits) }}</span>
          </div>
          <div v-else class="c is-fx" :data-row="row" :class="[band(row), { 'is-sel': state.spill, 'is-end': row === total - 1 }]"><span class="aux"></span><span></span></div>
        </template>
      </template>
      <div v-if="below" class="gap" :style="{ height: `${below}px` }"></div>
    </div>
  </div>
</template>
