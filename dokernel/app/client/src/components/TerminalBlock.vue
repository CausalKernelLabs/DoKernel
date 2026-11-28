<script setup lang="ts">
import { computed } from 'vue';
import type { Block, InfluenceRow, Span } from '../api';

const props = defineProps<{ block: Block }>();

const AXIS = '··········│··········';
const NAMES: Record<string, string> = { bold: 'b', 'tag-off': 't-off', 'tag-on': 't-on', 'tag-abstain': 't-abst' };

const classes = (span: Span) => span.style.split(' ').filter(Boolean).map((name) => NAMES[name] ?? name);
const tone = (row: InfluenceRow) => row.tone ?? 'dim';
const before = (row: InfluenceRow) => AXIS.slice(0, row.at ?? 0);
const after = (row: InfluenceRow) => AXIS.slice((row.at ?? 0) + (row.glyphs?.length ?? 0));
const names = computed(() => (props.block.type === 'influence' ? `${Math.max(12, ...props.block.rows.map((row) => row.name.length))}ch` : '12ch'));
</script>

<template>
  <div v-if="block.type === 'line'" class="line">
    <span v-for="(span, k) in block.spans" :key="k" :class="classes(span)">{{ span.text }}</span>
  </div>

  <template v-else-if="block.type === 'error'">
    <div class="out coral">{{ block.message }}</div>
    <div v-if="block.hint" class="out"><span class="dim">try</span> <b>{{ block.hint }}</b></div>
  </template>

  <div v-else-if="block.type === 'kv'" class="kv">
    <template v-for="[label, spans] in block.items" :key="label">
      <span class="dim">{{ label }}</span>
      <span><template v-for="(span, k) in spans" :key="k"><span :class="classes(span)">{{ span.text }}</span>{{ ' ' }}</template></span>
    </template>
  </div>

  <div v-else-if="block.type === 'help'" class="man fit">
    <template v-for="[command, text] in block.rows" :key="command">
      <span>{{ command }}</span><span class="dim">{{ text }}</span>
    </template>
  </div>

  <div v-else-if="block.type === 'panel'" class="panels">
    <div class="panel" :class="{ abst: block.tone === 'abstain' }">
      <h3>{{ block.title }}</h3>
      <div v-for="(spans, k) in block.lines" :key="k" class="row">
        <span v-for="(span, j) in spans" :key="j" :class="classes(span)">{{ span.text }}</span>
      </div>
    </div>
  </div>

  <template v-else-if="block.type === 'influence'">
    <div class="inf fit" :style="{ '--names': names }">
      <span class="dim">col</span><span class="dim">name</span>
      <span class="axis dim"><span>{{ block.low }}</span><span>0</span><span>{{ block.high }}</span></span>
      <span class="dim">effect</span><span></span>
      <template v-for="row in block.rows" :key="row.name">
        <span>{{ row.letter }}</span>
        <template v-if="row.state === 'off'">
          <span class="dim strike">{{ row.name }}</span>
          <span class="dist faint">·····················</span>
          <span><span class="t-off">off</span></span>
          <span class="dim">suppressed</span>
        </template>
        <template v-else-if="row.state === 'abstain'">
          <span :class="{ 'blue b': row.treatment }">{{ row.name }}</span>
          <span class="dist none">░░░░░░░░░░░░░░░░░░░░░</span>
          <span><span class="t-abst">#ABSTAIN</span></span>
          <span class="yellow">{{ row.note }}</span>
        </template>
        <template v-else>
          <span :class="{ 'blue b': row.treatment }">{{ row.name }}</span>
          <span class="dist"><span class="faint">{{ before(row) }}</span><span :class="tone(row)">{{ row.glyphs }}</span><span class="faint">{{ after(row) }}</span></span>
          <span class="b" :class="tone(row)">{{ row.effect }}</span>
          <span></span>
        </template>
      </template>
    </div>
    <div class="foot-note">{{ block.note }}</div>
  </template>
</template>
