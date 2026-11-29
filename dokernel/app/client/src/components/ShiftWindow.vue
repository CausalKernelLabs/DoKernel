<script setup lang="ts">
import { computed } from 'vue';
import type { Part } from '../api';
import { direction, percent, places, rowsText, signed } from '../format';
import type { Store } from '../store';

const props = defineProps<{ store: Store }>();
const state = props.store.state;

const LISTED = 8; // the most columns shown with a bar
const SMALL = 0.02; // a share of the change below this is no part of it
const NAMED = 6; // the most names in one sentence

const outcome = computed(() => props.store.outcome());
const shift = computed(() => state.shift);
const digits = computed(() => outcome.value?.decimals ?? places(shift.value?.observed));
const waiting = computed(() => !shift.value || shift.value.first !== state.range?.[0] || shift.value.last !== state.range?.[1]);
const answer = computed(() => {
  const s = shift.value;
  if (!s || s.abstain || s.observed === undefined || s.baseline === undefined || s.change === undefined || s.rest === undefined) return null;
  return {
    observed: s.observed, baseline: s.baseline, change: s.change, rest: s.rest, relative: s.relative ?? null,
    noise: s.noise ?? 0, baselineRows: s.baseline_rows ?? 0, leftOut: s.left_out ?? 0,
  };
});
const columns = computed(() => shift.value?.columns ?? []);
const ranked = computed(() => columns.value.filter((p) => p.state === 'ok').sort((a, b) => Math.abs(b.effect ?? 0) - Math.abs(a.effect ?? 0)));
const listed = computed(() => ranked.value.filter((p) => Math.abs(p.share ?? 0) >= SMALL).slice(0, LISTED));
const others = computed(() => ranked.value.filter((p) => !listed.value.includes(p)));
const off = computed(() => columns.value.filter((p) => p.state === 'off'));
const unread = computed(() => columns.value.filter((p) => p.state === 'abstain'));
const clipped = computed(() => ranked.value.filter((p) => p.clipped));
const scale = computed(() => Math.max(Math.abs(answer.value?.change ?? 0), Math.abs(answer.value?.rest ?? 0), ...listed.value.map((p) => Math.abs(p.effect ?? 0)), 1e-12));
const byChance = computed(() => !!answer.value && Math.abs(answer.value.change) < 2 * answer.value.noise);
const sized = computed(() => !!answer.value && Math.abs(answer.value.change) >= answer.value.noise); // large enough for shares of it to mean something

const moved = (part: Part) => signed(part.move ?? 0, Math.min(3, (props.store.column(part.name)?.decimals ?? 2) + 1));
const width = (value: number) => `${direction(value, digits.value) === 'flat' ? 0 : Math.max(3, Math.round((100 * Math.abs(value)) / scale.value))}%`;
const names = (parts: Part[]) => parts.slice(0, NAMED).map((p) => p.name).join(', ') + (parts.length > NAMED ? ` and ${parts.length - NAMED} more` : '');
const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1) + '.';
</script>

<template>
  <section class="win effect" aria-label="Shift window">
    <header class="bar-s"><i aria-hidden="true"></i><h2>Shift</h2></header>
    <div class="pane" :class="{ 'is-stale': waiting }">
      <div>
        <div class="eyebrow">{{ (outcome?.name ?? '').toUpperCase() }} IN ROWS {{ state.range ? rowsText(state.range) : '' }}</div>
        <div v-if="shift?.abstain">
          <div class="abstain-big">#ABSTAIN</div>
          <div class="small">{{ sentence(shift.abstain) }}</div>
        </div>
        <div v-else-if="answer">
          <div class="big"><b class="obs">{{ answer.observed.toFixed(digits) }}</b><span class="delta" :class="direction(answer.change, digits)">{{ signed(answer.change, digits) }}</span></div>
          <div class="small">
            The other {{ answer.baselineRows.toLocaleString('en-US') }} rows: mean {{ answer.baseline.toFixed(digits) }}.
            <template v-if="answer.relative !== null">A change of {{ signed(answer.relative * 100, 1) }}%.</template>
            Rows taken by chance differ by about ±{{ answer.noise.toFixed(digits) }}<template v-if="byChance">, so this change can be chance</template>.
          </div>
        </div>
        <div v-else class="small">Asking the model…</div>
      </div>
      <template v-if="answer">
        <ol class="parts" aria-label="The parts of the change, by column">
          <li v-for="part in listed" :key="part.name" :class="direction(part.effect ?? 0, digits)">
            <span class="who"><b>{{ part.name }}</b><span>{{ moved(part) }}</span></span>
            <span class="pts">{{ signed(part.effect ?? 0, digits) }}</span>
            <span class="track" aria-hidden="true"><i :style="{ width: width(part.effect ?? 0) }"></i></span>
            <span class="pct">{{ sized ? percent(part.share ?? 0) : '' }}</span>
          </li>
          <li class="rest">
            <span class="who"><b>not explained</b></span>
            <span class="pts">{{ signed(answer.rest, digits) }}</span>
            <span class="track" aria-hidden="true"><i :style="{ width: width(answer.rest) }"></i></span>
            <span class="pct">{{ sized ? percent(answer.rest / answer.change) : '' }}</span>
          </li>
        </ol>
        <div v-if="others.length || off.length || unread.length || clipped.length || answer.leftOut" class="small">
          <template v-if="others.length">Little or no part: {{ names(others) }}. </template>
          <template v-if="off.length">Suppressed, not asked: {{ names(off) }}. </template>
          <template v-if="unread.length">Not read by the model: {{ names(unread) }}. </template>
          <template v-if="clipped.length">The change of {{ names(clipped) }} is larger than the model reads, so its part is too small. </template>
          <template v-if="answer.leftOut">{{ answer.leftOut.toLocaleString('en-US') }} rows with a missing value were left out.</template>
        </div>
        <div class="note">
          Each part is the model's estimate of what the column's own change did to {{ outcome?.name ?? 'the outcome' }}. The model is asked on the other rows, one column at a time.
          A column that acts through another column shares its part with it, so the parts need not add up to the change.
        </div>
      </template>
    </div>
  </section>
</template>
