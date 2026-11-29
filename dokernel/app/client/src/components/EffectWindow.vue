<script setup lang="ts">
import { computed } from 'vue';
import { areaPath, direction, fixed, places, signed } from '../format';
import type { Store } from '../store';

const props = defineProps<{ store: Store }>();
const state = props.store.state;

const W = 300;
const H = 86;

const treatment = computed(() => props.store.treatment());
const outcome = computed(() => props.store.outcome());
const answer = computed(() => state.answer);
const digits = computed(() => outcome.value?.decimals ?? places(answer.value?.expected));
const sign = computed(() => (answer.value?.change === undefined ? 'flat' : direction(answer.value.change, digits.value)));
const plot = computed(() => {
  const curves = answer.value?.curves;
  if (!curves || !curves.x.length) return null;
  const low = curves.x[0];
  const high = curves.x[curves.x.length - 1];
  const peak = Math.max(...curves.before, ...curves.after);
  const ticks = [0, 1, 2, 3].map((k) => ({ x: (W * k) / 3, text: (low + ((high - low) * k) / 3).toFixed(digits.value), anchor: k === 0 ? 'start' : k === 3 ? 'end' : 'middle' }));
  return {
    before: areaPath(curves.x, curves.before, low, high, W, H, peak),
    after: answer.value?.abstain ? 'M0,0' : areaPath(curves.x, curves.after, low, high, W, H, peak),
    ticks,
  };
});

function moved(event: Event, final: boolean): void {
  void props.store.dial(Number((event.target as HTMLInputElement).value), final);
}
</script>

<template>
  <section class="win effect" aria-label="Effect window">
    <header class="bar-s"><i aria-hidden="true"></i><h2>Effect</h2></header>
    <div v-if="!treatment" class="pane">
      <div class="small">Select a column by its letter, then choose <b>Intervene</b> to see what setting it does to {{ outcome?.name ?? 'the outcome' }}.</div>
      <div class="small">Or drag over the rows where {{ outcome?.name ?? 'the outcome' }} changed, then choose <b>Explain shift</b> to see which columns moved it.</div>
    </div>
    <div v-else class="pane" :class="{ 'is-stale': state.stale || (state.working > 0 && !answer) }">
      <div>
        <div class="eyebrow">{{ (outcome?.name ?? '').toUpperCase() }} UNDER DO()</div>
        <div v-if="answer?.abstain">
          <div class="abstain-big">#ABSTAIN</div>
          <div class="small">{{ answer.abstain }}.</div>
        </div>
        <div v-else-if="answer?.expected !== undefined && answer.change !== undefined && answer.observed !== undefined">
          <div class="big"><b>{{ answer.expected.toFixed(digits) }}</b><span class="delta" :class="sign">{{ signed(answer.change, digits) }}</span></div>
          <div class="small">
            Observed mean {{ answer.observed.toFixed(digits) }}.
            <template v-if="answer.band">Across repeats {{ answer.band[0].toFixed(digits) }} to {{ answer.band[1].toFixed(digits) }}.</template>
          </div>
        </div>
        <div v-else class="small">Asking the model…</div>
      </div>
      <div class="plot">
        <svg viewBox="0 0 300 104" role="img" :aria-label="`Predicted ${outcome?.name ?? 'outcome'} before and under the intervention`">
          <path class="obs" :d="plot?.before ?? 'M0,0'" />
          <path class="do" :d="plot?.after ?? 'M0,0'" />
          <line class="axis" x1="0" y1="86" x2="300" y2="86" />
          <text v-for="tick in plot?.ticks ?? []" :key="tick.x" :x="tick.x === 0 ? 2 : tick.x === 300 ? 298 : tick.x" y="100" :text-anchor="tick.anchor">{{ tick.text }}</text>
        </svg>
      </div>
      <div class="legend">
        <span><i class="obs"></i>Predicted now</span>
        <span><i></i>Under do()</span>
      </div>
      <div class="dial">
        <label for="dial">{{ treatment.name }}</label>
        <input
          id="dial" type="range" :min="treatment.min" :max="treatment.max" :step="treatment.step" :value="state.value ?? treatment.mean ?? 0"
          @input="moved($event, false)" @change="moved($event, true)"
        >
        <output for="dial">{{ state.value === null ? '' : fixed(treatment, state.value) }}</output>
      </div>
    </div>
  </section>
</template>
