<script setup lang="ts">
import { computed } from 'vue';
import { bellPath, signed } from '../format';

const props = defineProps<{ name: string; outcome: string; effect: number; spread: number; limit: number }>();

const tone = computed(() => (Math.abs(props.effect) < 0.05 ? 'flat' : props.effect < 0 ? 'down' : 'up'));
const label = computed(() => signed(props.effect, 2));
const path = computed(() => bellPath(props.effect, props.spread, 100, 23, -props.limit, props.limit));
</script>

<template>
  <svg viewBox="0 0 100 24" preserveAspectRatio="none" role="img" :aria-label="`Influence of ${name} on ${outcome}: ${label} SD`">
    <path class="zero" d="M50,0 V24" />
    <path class="dist" :class="tone" :d="path" />
  </svg>
  <span class="lab" :class="`fg-${tone}`">{{ label }}</span>
</template>
