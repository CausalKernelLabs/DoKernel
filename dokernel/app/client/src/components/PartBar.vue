<script setup lang="ts">
import { computed } from 'vue';
import { direction, signed } from '../format';

// One column's part in a change of the outcome, for row 2: a bar from the zero line, as long as the part is large beside the largest one.
const props = defineProps<{ name: string; outcome: string; effect: number; reach: number; digits: number }>();

const tone = computed(() => direction(props.effect, props.digits));
const label = computed(() => signed(props.effect, props.digits));
const width = computed(() => (props.reach > 0 ? (46 * Math.abs(props.effect)) / props.reach : 0));
</script>

<template>
  <svg viewBox="0 0 100 24" preserveAspectRatio="none" role="img" :aria-label="`Part of ${name} in the change of ${outcome}: ${label}`">
    <path class="zero" d="M50,0 V24" />
    <rect v-if="tone !== 'flat'" class="part" :class="tone" :x="effect < 0 ? 50 - width : 50" y="6" :width="width" height="13" />
  </svg>
  <span class="lab" :class="`fg-${tone}`">{{ label }}</span>
</template>
