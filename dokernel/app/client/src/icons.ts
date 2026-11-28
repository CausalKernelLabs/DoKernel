/* DoKernel UI icons. Made from public/assets/icons/*.svg by tools/make.mjs: change those files, not this one. */
export const ICONS: Record<string, string> = {
  "abstain": "<path d=\"M12 4 21 19.5H3z\"/><path d=\"M12 10v4M12 16.8v.01\"/>",
  "bang": "<path d=\"M12 5v9M12 18.5v.5\"/>",
  "certificate": "<circle cx=\"12\" cy=\"9\" r=\"6\"/><path d=\"m8.4 14-1.4 7 5-2.5 5 2.5-1.4-7\"/><path d=\"m9.6 9.2 1.7 1.7 3.1-3.6\"/>",
  "check": "<path d=\"M5 12.5l4.5 4.5L19 7\"/>",
  "chevron-down": "<path d=\"m6 9 6 6 6-6\"/>",
  "chevron-right": "<path d=\"m9 6 6 6-6 6\"/>",
  "close": "<path d=\"M6 6l12 12M18 6 6 18\"/>",
  "column": "<rect x=\"3\" y=\"4\" width=\"18\" height=\"16\" rx=\"2\"/><path d=\"M9 4h6v16H9z\" fill=\"currentColor\"/>",
  "compare": "<rect x=\"3\" y=\"4\" width=\"7\" height=\"16\" rx=\"1.5\"/><rect x=\"14\" y=\"4\" width=\"7\" height=\"16\" rx=\"1.5\"/>",
  "copy": "<rect x=\"8\" y=\"8\" width=\"12\" height=\"12\" rx=\"2\"/><path d=\"M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2\"/>",
  "download": "<path d=\"M12 4v11M7.5 10.5 12 15l4.5-4.5M4 20h16\"/>",
  "effect": "<path d=\"M2 20h20\"/><path d=\"M2.5 16.5c2.5 0 3-6 5.5-6 1.5 0 2.3 2.2 3 4\"/><path d=\"M9.5 16.5c3.2 0 3.2-12.5 6.2-12.5s3 12.5 6.3 12.5\"/>",
  "file": "<path d=\"M7 3h7l5 5v11a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z\"/><path d=\"M14 3v5h5\"/><path d=\"M9 13h6M9 17h6\"/>",
  "filter": "<path d=\"M3 5h18l-7 8.5V20l-4-2v-4.5z\"/>",
  "graph": "<circle cx=\"5\" cy=\"6\" r=\"2.5\"/><circle cx=\"19\" cy=\"6\" r=\"2.5\"/><circle cx=\"12\" cy=\"18\" r=\"2.5\"/><path d=\"M7.5 6h9M6.3 8.2l4.4 7.6M17.7 8.2l-4.4 7.6\"/>",
  "help": "<circle cx=\"12\" cy=\"12\" r=\"9\"/><path d=\"M9.5 9.5a2.5 2.5 0 1 1 3.7 2.2c-.8.4-1.2 1-1.2 1.8M12 17v.01\"/>",
  "influence": "<path d=\"M3 20h18\"/><path d=\"M3 16c4.5 0 5-11 9-11s4.5 11 9 11\"/>",
  "info": "<circle cx=\"12\" cy=\"12\" r=\"9\"/><path d=\"M12 11v5.5M12 7.5v.01\"/>",
  "intervene": "<rect x=\"2\" y=\"8\" width=\"4\" height=\"13\" rx=\"1.5\"/><rect x=\"10\" y=\"3\" width=\"4\" height=\"13\" rx=\"1.5\" fill=\"currentColor\"/><rect x=\"18\" y=\"8\" width=\"4\" height=\"13\" rx=\"1.5\"/>",
  "more": "<path d=\"M5 12h.01M12 12h.01M19 12h.01\" stroke-width=\"3\"/>",
  "open": "<path d=\"M3 7a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z\"/>",
  "outcome": "<circle cx=\"12\" cy=\"12\" r=\"9\"/><circle cx=\"12\" cy=\"12\" r=\"4.5\"/><path d=\"M12 12v.01\"/>",
  "play": "<path d=\"M7 5v14l12-7z\"/>",
  "plus": "<path d=\"M12 5v14M5 12h14\"/>",
  "redo": "<path d=\"m16 5 4 4-4 4\"/><path d=\"M20 9H10a6 6 0 0 0 0 12h3\"/>",
  "reset": "<path d=\"M3.5 12a8.5 8.5 0 1 0 8.5-8.5c-2.4 0-4.6 1-6.2 2.6L3.5 8.5\"/><path d=\"M3.5 3.5v5h5\"/>",
  "restore": "<circle cx=\"12\" cy=\"12\" r=\"9\"/><path d=\"m8 12.5 3 3 5-6.5\"/>",
  "search": "<circle cx=\"11\" cy=\"11\" r=\"7\"/><path d=\"m20 20-4-4\"/>",
  "settings": "<path d=\"M4 7h8.500M17.5 7H20M4 17h2.5M11.5 17H20\"/><circle cx=\"15\" cy=\"7\" r=\"2.5\"/><circle cx=\"9\" cy=\"17\" r=\"2.5\"/>",
  "sheet": "<rect x=\"3\" y=\"4\" width=\"18\" height=\"16\" rx=\"2\"/><path d=\"M3 9.5h18M3 14.75h18M9 4v16\"/>",
  "sort": "<path d=\"M7 20V4M3.5 7.5 7 4l3.5 3.5\"/><path d=\"M17 4v16M13.5 16.5 17 20l3.5-3.5\"/>",
  "suppress": "<circle cx=\"12\" cy=\"12\" r=\"9\"/><path d=\"M5.6 18.4 18.4 5.6\"/>",
  "terminal": "<rect x=\"3\" y=\"4\" width=\"18\" height=\"16\" rx=\"2\"/><path d=\"m7 9.5 3 2.5-3 2.5M12.5 15H17\"/>",
  "undo": "<path d=\"M8 5 4 9l4 4\"/><path d=\"M4 9h10a6 6 0 0 1 0 12h-3\"/>"
};

/** Puts all icons in the page as one sprite, so that <use href="#ico-name"> finds them. */
export function installIcons(): void {
  if (document.getElementById('dok-icons')) return;
  const symbols = Object.entries(ICONS).map(([name, body]) => `<symbol id="ico-${name}" viewBox="0 0 24 24">${body}</symbol>`).join('');
  document.body.insertAdjacentHTML('afterbegin', `<svg id="dok-icons" width="0" height="0" style="position:absolute" aria-hidden="true">${symbols}</svg>`);
}
