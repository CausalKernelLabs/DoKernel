<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue';

defineProps<{ here: 'sheet' | 'terminal'; file: string | null; status: string; busy: boolean }>();

const open = ref(false);
const menu = ref<HTMLElement | null>(null);
const asset = (path: string) => `assets/${path}`;

function away(event: MouseEvent): void {
  if (menu.value && !menu.value.contains(event.target as Node)) open.value = false;
}
onMounted(() => document.addEventListener('click', away));
onBeforeUnmount(() => document.removeEventListener('click', away));
</script>

<template>
  <nav class="menubar" aria-label="Menu bar">
    <div class="brand"><img :src="asset('brand/dokernel.svg')" alt="DoKernel" width="105" height="24"></div>
    <button>File</button>
    <button>Edit</button>
    <button>View</button>
    <button>Data</button>
    <button :class="{ 'is-here': here === 'sheet' }">Causal</button>
    <div ref="menu" class="menu" @keydown.esc="open = false">
      <button :class="{ 'is-here': here === 'terminal' }" aria-haspopup="true" :aria-expanded="open" aria-controls="window-menu" @click="open = !open">Window</button>
      <ul id="window-menu" :hidden="!open">
        <li>
          <a href="index.html" :aria-current="here === 'sheet' ? 'page' : undefined">
            <img :src="asset('windows/sheet.svg')" width="20" height="20" alt="">Sheet{{ file ? `: ${file}` : '' }}
          </a>
        </li>
        <li>
          <a href="terminal.html" :aria-current="here === 'terminal' ? 'page' : undefined">
            <img :src="asset('windows/terminal.svg')" width="20" height="20" alt="">Terminal: dok
          </a>
        </li>
      </ul>
    </div>
    <button>Help</button>
    <div class="model" :class="{ 'is-busy': busy }" role="status"><i aria-hidden="true"></i><span>{{ status }}</span></div>
  </nav>
</template>
