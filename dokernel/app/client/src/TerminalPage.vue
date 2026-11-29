<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import { api } from './api';
import type { Described } from './api';
import CommandsWindow from './components/CommandsWindow.vue';
import MenuBar from './components/MenuBar.vue';
import TerminalWindow from './components/TerminalWindow.vue';

const described = ref<Described | null>(null);
const ready = ref(false);
const opening = ref<string[]>([]);

const status = computed(() => {
  const file = described.value?.file;
  return file ? `Model ready, ${file.rows.toLocaleString('en-US')} rows` : 'No file open';
});

async function refresh(): Promise<void> {
  described.value = await api.session().catch(() => described.value);
}

onMounted(async () => {
  await refresh();
  opening.value = described.value?.file ? ['dok influence'] : ['dok help'];
  ready.value = true;
});
</script>

<template>
  <div class="desk">
    <MenuBar here="terminal" :file="described?.file?.name ?? null" :status="status" :busy="false" />
    <div class="stage">
      <TerminalWindow v-if="ready" :api="api" :opening="opening" @ran="refresh" />
      <CommandsWindow :described="described" />
    </div>
  </div>
</template>
