<script setup lang="ts">
import { computed, onMounted, watchEffect } from 'vue';
import { api } from './api';
import EffectWindow from './components/EffectWindow.vue';
import MenuBar from './components/MenuBar.vue';
import SheetWindow from './components/SheetWindow.vue';
import ShiftWindow from './components/ShiftWindow.vue';
import { createStore } from './store';

const store = createStore(api);
const state = store.state;

const status = computed(() => {
  const file = state.described?.file;
  if (state.working > 0) return 'Working';
  return file ? `Model ready, ${file.rows.toLocaleString('en-US')} rows` : 'No file open';
});

watchEffect(() => {
  document.title = state.described?.file ? `DoKernel: ${state.described.file.name}` : 'DoKernel';
});
onMounted(() => void store.load());
</script>

<template>
  <div class="desk">
    <MenuBar here="sheet" :file="state.described?.file?.name ?? null" :status="status" :busy="state.working > 0" />
    <div class="stage">
      <SheetWindow :store="store" />
      <div class="side">
        <ShiftWindow v-if="state.explaining && state.range" :store="store" />
        <EffectWindow v-else :store="store" />
      </div>
    </div>
  </div>
</template>
