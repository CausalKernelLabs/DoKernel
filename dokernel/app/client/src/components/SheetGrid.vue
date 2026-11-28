<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import type { Column, Score } from '../api';
import { axisLimit, cellText, fixed, places, signed } from '../format';
import type { Store } from '../store';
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

const columns = computed<Column[]>(() => state.described?.columns ?? []);
const total = computed(() => state.described?.file?.rows ?? 0);
const treatment = computed(() => props.store.treatment());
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

const selected = (column: Column) => !state.spill && column.name === state.selected;
const raw = (row: number, index: number) => state.rows.get(row)?.[index] ?? null;
const under = (row: number) => state.perRow[String(row)];
const move = (row: number) => signed(under(row).after - under(row).before, digits.value);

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
    <div class="grid" :style="template" :class="{ 'is-stale': state.stale }">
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
        <div v-if="column.kind === 'outcome'" class="sp b fg-y" :class="[tone(column), { 'is-sel': selected(column) }]">outcome</div>
        <div v-else-if="column.kind === 'text'" class="sp" :class="[tone(column), { 'is-sel': selected(column) }]">{{ index === 0 ? 'influence' : '' }}</div>
        <div v-else-if="column.suppressed" class="sp is-off" :class="{ 'is-sel': selected(column) }">off</div>
        <div v-else-if="scores.get(column.name)?.state === 'ok'" class="sp spark" :class="[tone(column), { 'is-sel': selected(column) }]">
          <Sparkline :name="column.name" :outcome="outcome?.name ?? ''" :effect="scores.get(column.name)!.effect_sd!" :spread="scores.get(column.name)!.spread_sd!" :limit="limit" />
        </div>
        <div v-else-if="scores.get(column.name)?.state === 'abstain'" class="sp b is-abst fg-ink" :class="{ 'is-sel': selected(column) }" :title="scores.get(column.name)!.reason">#ABSTAIN</div>
        <div v-else class="sp" :class="[tone(column), { 'is-sel': selected(column) }]">…</div>
      </template>
      <template v-if="spill">
        <div v-if="abstained" class="sp b is-abst fg-ink" :class="{ 'is-sel': state.spill }">#ABSTAIN</div>
        <div v-else class="sp b is-fx fg-fx" :class="{ 'is-sel': state.spill }">{{ state.answer?.change === undefined ? '…' : signed(state.answer.change, digits) }}</div>
      </template>

      <div v-if="above" class="gap" :style="{ height: `${above}px` }"></div>
      <template v-for="row in shown" :key="row">
        <div class="c n">{{ row + 3 }}</div>
        <template v-for="(column, index) in columns" :key="column.name">
          <div v-if="column.name === treatment?.name && state.value !== null" class="c b sb is-do fg-do" :class="{ 'is-sel': selected(column), 'is-end': row === total - 1 }">
            <span class="aux strike">{{ cellText(column, raw(row, index)) }}</span><span>{{ fixed(column, state.value) }}</span><span class="tri" aria-hidden="true"></span>
          </div>
          <div
            v-else class="c"
            :class="[tone(column), { l: column.kind === 'text', 'fg-off': column.suppressed, 'b fg-y': column.kind === 'outcome', 'is-sel': selected(column), 'is-end': row === total - 1 }]"
          ><span class="aux"></span><span>{{ cellText(column, raw(row, index)) }}</span></div>
        </template>
        <template v-if="spill">
          <div v-if="abstained" class="c b sb is-abst" :class="{ 'is-sel': state.spill, 'is-end': row === total - 1 }"><span class="aux"></span><span>#ABSTAIN</span></div>
          <div v-else-if="under(row)" class="c b sb is-fx fg-fx" :class="{ 'is-sel': state.spill, 'is-end': row === total - 1 }">
            <span class="aux" :class="move(row).startsWith('+') ? 'fg-up' : move(row).startsWith('0') ? '' : 'fg-down'">{{ move(row) }}</span><span>{{ under(row).after.toFixed(digits) }}</span>
          </div>
          <div v-else class="c is-fx" :class="{ 'is-sel': state.spill, 'is-end': row === total - 1 }"><span class="aux"></span><span></span></div>
        </template>
      </template>
      <div v-if="below" class="gap" :style="{ height: `${below}px` }"></div>
    </div>
  </div>
</template>
