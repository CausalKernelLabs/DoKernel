// Makes the files that the pages load from their sources:
//   tokens.json                    ->  src/styles/tokens.css
//   public/assets/icons/*.svg      ->  src/icons.ts
// Run:  node tools/make.mjs   (npm run dev and npm run build do it first)
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const tokens = JSON.parse(readFileSync(join(ROOT, 'tokens.json'), 'utf8'));
const names = (folder) => readdirSync(join(ROOT, 'public', 'assets', folder)).filter((f) => f.endsWith('.svg')).map((f) => f.slice(0, -4)).sort();

let css = '/* DoKernel UI tokens. Made from tokens.json by tools/make.mjs: change that file, not this one. */\n\n:root {\n';
for (const family of ['color', 'pattern', 'radius', 'line', 'shadow']) {
  let group = null;
  for (const t of tokens[family].tokens) {
    const title = t.group || family;
    if (title !== group) css += (group === null && family === 'color' ? '' : '\n') + `  /* ${title} */\n`;
    group = title;
    css += `  --${t.name}: ${t.value};\n`;
  }
}
css += '\n  /* type */\n';
for (const [name, stack] of Object.entries(tokens.type.families)) css += `  --${name}: ${stack};\n`;
css += '}\n';
writeFileSync(join(ROOT, 'src', 'styles', 'tokens.css'), css);

const icons = {};
for (const name of names('icons')) {
  const svg = readFileSync(join(ROOT, 'public', 'assets', 'icons', name + '.svg'), 'utf8');
  icons[name] = svg.slice(svg.indexOf('>') + 1, svg.lastIndexOf('</svg>')).replace(/>\s+</g, '><').trim();
}
writeFileSync(join(ROOT, 'src', 'icons.ts'),
  '/* DoKernel UI icons. Made from public/assets/icons/*.svg by tools/make.mjs: change those files, not this one. */\n'
  + 'export const ICONS: Record<string, string> = ' + JSON.stringify(icons, null, 2) + ';\n\n'
  + '/** Puts all icons in the page as one sprite, so that <use href="#ico-name"> finds them. */\n'
  + 'export function installIcons(): void {\n'
  + "  if (document.getElementById('dok-icons')) return;\n"
  + "  const symbols = Object.entries(ICONS).map(([name, body]) => `<symbol id=\"ico-${name}\" viewBox=\"0 0 24 24\">${body}</symbol>`).join('');\n"
  + "  document.body.insertAdjacentHTML('afterbegin', `<svg id=\"dok-icons\" width=\"0\" height=\"0\" style=\"position:absolute\" aria-hidden=\"true\">${symbols}</svg>`);\n"
  + '}\n');

console.log('tokens.css, icons.ts:', Object.keys(icons).length, 'icons');
