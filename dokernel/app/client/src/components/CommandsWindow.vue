<script setup lang="ts">
import { computed } from 'vue';
import type { Described } from '../api';
import { doExpr, fixed, range, startValue } from '../format';

const props = defineProps<{ described: Described | null }>();

const causes = computed(() => props.described?.columns.filter((c) => c.kind === 'cause') ?? []);
const outcome = computed(() => props.described?.columns.find((c) => c.kind === 'outcome') ?? null);
const first = computed(() => causes.value[0] ?? null);
const second = computed(() => causes.value[1] ?? first.value);
const lines = computed(() => {
  if (!first.value || !second.value || !outcome.value) {
    return { set: ['=DO(B:B, 75)', 'dok do temperature=75'], off: ['=SUPPRESS(D:D)', 'dok suppress humidity'], inf: ['=INFLUENCE(B:B, E:E)', 'dok influence temperature'] };
  }
  const value = startValue(first.value);
  return {
    set: [`=${doExpr(first.value, value)}`, `dok do ${first.value.name}=${fixed(first.value, value)}`],
    off: [`=SUPPRESS(${range(second.value)})`, `dok suppress ${second.value.name}`],
    inf: [`=INFLUENCE(${range(first.value)}, ${range(outcome.value)})`, `dok influence ${first.value.name}`],
  };
});
</script>

<template>
  <section class="win win-side help" aria-label="Commands window">
    <header class="bar-s"><i aria-hidden="true"></i><h2>Commands</h2></header>
    <div class="pane">
      <p>The sheet and the terminal use the same verbs. A formula in a cell and a command at the prompt run the same query.</p>
      <div class="pair do">
        <h3>INTERVENE</h3>
        <div class="code"><span class="fx">fx</span><span>{{ lines.set[0] }}</span></div>
        <div class="code sh"><span class="ps">$</span><span>{{ lines.set[1] }}</span></div>
      </div>
      <div class="pair off">
        <h3>SUPPRESS</h3>
        <div class="code"><span class="fx">fx</span><span>{{ lines.off[0] }}</span></div>
        <div class="code sh"><span class="ps">$</span><span>{{ lines.off[1] }}</span></div>
      </div>
      <div class="pair inf">
        <h3>INFLUENCE</h3>
        <div class="code"><span class="fx">fx</span><span>{{ lines.inf[0] }}</span></div>
        <div class="code sh"><span class="ps">$</span><span>{{ lines.inf[1] }}</span></div>
      </div>
      <div class="callout"><code>#ABSTAIN</code> shows in the cell and in the terminal when the model cannot be asked. In a shell, <code>dok</code> then also returns a non-zero exit code, so a script can branch on it.</div>
    </div>
  </section>
</template>
