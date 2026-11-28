<script setup lang="ts">
import { computed, ref } from 'vue';
import { fixed, formula, places, range, signed } from '../format';
import type { Store } from '../store';
import SheetGrid from './SheetGrid.vue';

const props = defineProps<{ store: Store }>();
const state = props.store.state;

const dropping = ref(false);
const selected = computed(() => props.store.column(state.selected));
const treatment = computed(() => props.store.treatment());
const outcome = computed(() => props.store.outcome());
const isCause = computed(() => selected.value?.kind === 'cause' && !state.spill);
const isTreatment = computed(() => isCause.value && selected.value?.name === treatment.value?.name);
const isOff = computed(() => isCause.value && !isTreatment.value && !!selected.value?.suppressed);
const noCommand = computed(() => !isCause.value || isTreatment.value);
const digits = computed(() => outcome.value?.decimals ?? places(state.answer?.expected));
const text = computed(() => formula({ selected: selected.value, outcome: outcome.value, treatment: treatment.value, value: state.value }, state.spill));
const name = computed(() => (state.spill ? 'fx' : selected.value ? range(selected.value) : ''));
const query = computed(() => (treatment.value && state.value !== null ? `do(${treatment.value.name} = ${fixed(treatment.value, state.value)})` : ''));

function drop(event: DragEvent): void {
  dropping.value = false;
  const file = event.dataTransfer?.files?.[0];
  if (file) void props.store.upload(file);
}
</script>

<template>
  <section
    class="win win-main sheet" :class="{ 'is-drop': dropping }" aria-label="Sheet window"
    @dragover.prevent="dropping = true" @dragleave.self="dropping = false" @drop.prevent="drop"
  >
    <header class="bar">
      <button class="box" aria-label="Close window"><i></i></button>
      <span class="stripes" aria-hidden="true"></span>
      <h1>{{ state.described?.file?.name ?? 'No file open' }}</h1>
      <span class="stripes" aria-hidden="true"></span>
      <button class="box zoom" aria-label="Zoom window"><i></i></button>
    </header>

    <div class="tools">
      <button class="btn" :class="{ 'is-on': isTreatment, 'is-muted': !isCause }" :disabled="noCommand" :aria-pressed="isTreatment" @click="store.intervene()">
        <span class="chip">do()</span><span>{{ isTreatment ? 'Intervening' : 'Intervene' }}</span>
      </button>
      <button class="btn" :class="{ 'is-on': isOff, 'is-muted': noCommand }" :disabled="noCommand" :aria-pressed="isOff" @click="store.toggleSuppress()">
        <svg class="ico ico-s" aria-hidden="true"><use href="#ico-suppress" /></svg>
        <span>{{ isOff ? 'Restore' : 'Suppress' }}</span>
      </button>
      <span class="sep" aria-hidden="true"></span>
      <button class="btn">Sort</button>
      <button class="btn">Filter</button>
      <button class="btn end" @click="store.reset()">Reset</button>
    </div>

    <div class="formula">
      <span class="namebox">{{ name }}</span>
      <label for="fx" class="fx">fx</label>
      <input id="fx" readonly :value="text">
    </div>

    <SheetGrid v-if="state.described?.file" :store="store" />
    <div v-else class="empty">
      <p><b>Drop a CSV file here</b> to open it.</p>
      <p>Or start with a file: <code>dok serve machines.csv</code></p>
    </div>
    <div v-if="state.error" class="trouble" role="alert">{{ state.error }}</div>

    <footer class="foot">
      <div class="tabs" role="group" aria-label="Sheets">
        <button aria-pressed="true">Data</button>
        <button aria-pressed="false">Influence</button>
        <button aria-pressed="false">Compare</button>
        <button class="add" aria-label="Add sheet">+</button>
      </div>
      <div v-if="query" class="status" :class="{ 'is-stale': state.stale }">
        <span class="q">{{ query }}</span>
        <template v-if="state.answer?.abstain"><span class="v is-abst">#ABSTAIN</span></template>
        <template v-else-if="state.answer?.expected !== undefined && state.answer.change !== undefined">
          <span class="r">mean {{ state.answer.expected.toFixed(digits) }}</span>
          <span class="r">change {{ signed(state.answer.change, digits) }}</span>
        </template>
      </div>
    </footer>
  </section>
</template>
