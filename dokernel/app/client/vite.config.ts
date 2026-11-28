import { fileURLToPath } from 'node:url';
import vue from '@vitejs/plugin-vue';
import { defineConfig } from 'vite';

const here = (path: string) => fileURLToPath(new URL(path, import.meta.url));

// The two pages are built into ../web, which the Python server serves and the repository keeps.
export default defineConfig({
  plugins: [vue()],
  base: './',
  build: {
    outDir: here('../web'),
    emptyOutDir: true,
    assetsDir: 'bundle',
    rollupOptions: { input: { index: here('./index.html'), terminal: here('./terminal.html') } },
  },
  server: { proxy: { '/api': 'http://127.0.0.1:8765' } },
  test: { environment: 'node', include: ['src/**/*.test.ts'] },
});
