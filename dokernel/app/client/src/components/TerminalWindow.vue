<script setup lang="ts">
import { nextTick, onMounted, reactive, ref } from 'vue';
import type { Api, Block } from '../api';
import TerminalBlock from './TerminalBlock.vue';

const props = defineProps<{ api: Api; opening: string[] }>();
const emit = defineEmits<{ ran: [line: string] }>();

interface Entry {
  id: number;
  line: string;
  blocks: Block[];
}

const entries = reactive<Entry[]>([]);
const history: string[] = [];
const screen = ref<HTMLElement | null>(null);
const input = ref<HTMLInputElement | null>(null);
const focused = ref(false);
const caret = reactive({ before: '', at: ' ', after: '' });
let at = 0;
let next = 0;

// The command line as it stays on the screen: dok in bold, the do() argument in blue.
function paint(text: string): { text: string; cls: string }[] {
  const dok = /^(\s*)dok(\s+|$)(.*)$/.exec(text);
  if (!dok) return [{ text, cls: '' }];
  const parts = [{ text: dok[1], cls: '' }, { text: 'dok', cls: 'b' }, { text: dok[2], cls: '' }];
  const set = /^(do\s+)(\S+)(.*)$/.exec(dok[3]);
  if (set) parts.push({ text: set[1], cls: '' }, { text: set[2], cls: 'blue b' }, { text: set[3], cls: '' });
  else parts.push({ text: dok[3], cls: '' });
  return parts;
}

async function run(text: string): Promise<void> {
  if (text.trim() === 'clear') return void entries.splice(0);
  const entry = reactive<Entry>({ id: next++, line: text, blocks: [] });
  entries.push(entry);
  if (text.trim()) {
    try {
      entry.blocks = (await props.api.command(text)).blocks;
    } catch (error) {
      entry.blocks = [{ type: 'error', message: error instanceof Error ? error.message : String(error), hint: null }];
    }
    emit('ran', text);
  }
  await nextTick();
  if (screen.value) screen.value.scrollTop = screen.value.scrollHeight;
}

// The visible line follows the hidden input, with a block cursor at the caret.
function sync(): void {
  const box = input.value;
  if (!box) return;
  const value = box.value;
  const index = box.selectionStart ?? value.length;
  Object.assign(caret, { before: value.slice(0, index), at: value.charAt(index) || ' ', after: value.slice(index + 1) });
}

function key(event: KeyboardEvent): void {
  const box = input.value;
  if (!box) return;
  if (event.key === 'Enter') {
    const text = box.value;
    if (text.trim()) history.push(text);
    at = history.length;
    box.value = '';
    void run(text);
  } else if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
    event.preventDefault();
    at = Math.max(0, Math.min(history.length, at + (event.key === 'ArrowUp' ? -1 : 1)));
    box.value = history[at] ?? '';
  }
  window.setTimeout(sync, 0);
}

function clicked(): void {
  if (String(window.getSelection()) === '') input.value?.focus({ preventScroll: true });
}

onMounted(async () => {
  for (const line of props.opening) await run(line);
  input.value?.focus({ preventScroll: true });
  sync();
});
</script>

<template>
  <section class="win win-main term" aria-label="Terminal window">
    <header class="bar">
      <button class="box" aria-label="Close window"><i></i></button>
      <span class="stripes" aria-hidden="true"></span>
      <h1>Terminal: dok</h1>
      <span class="stripes" aria-hidden="true"></span>
      <button class="box zoom" aria-label="Zoom window"><i></i></button>
    </header>
    <div ref="screen" class="screen" @click="clicked">
      <div class="tty">
        <div v-for="entry in entries" :key="entry.id" class="block">
          <div class="cmd"><span class="ps">$</span><span class="typed"><span v-for="(part, k) in paint(entry.line)" :key="k" :class="part.cls">{{ part.text }}</span></span></div>
          <TerminalBlock v-for="(block, k) in entry.blocks" :key="k" :block="block" />
        </div>
        <div class="cmd prompt" :class="{ 'is-focus': focused }">
          <span class="ps">$</span>
          <span class="typed" aria-hidden="true"><span>{{ caret.before }}</span><span class="cur">{{ caret.at }}</span><span>{{ caret.after }}</span></span>
          <input
            ref="input" aria-label="dok command" autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false"
            @keydown="key" @input="sync" @keyup="sync" @click="sync" @select="sync" @focus="focused = true; sync()" @blur="focused = false"
          >
        </div>
      </div>
    </div>
  </section>
</template>
