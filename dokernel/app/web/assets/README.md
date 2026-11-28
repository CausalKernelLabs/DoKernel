# DoKernel UI assets

All drawings that the UI uses. Open `app/kit.html` in a browser to see each one, with the tokens and the parts of the UI.

## Folders

| Folder | What | Made from |
| --- | --- | --- |
| `brand/` | The mark, the name next to the mark, the tab icon and the phone icon | Copies of `Desktop/Tempric/dokernel/dokernel_brand` (2026-11-28). Do not change them here |
| `icons/` | 34 line icons, one file each | Source |
| `windows/` | 6 colour icons: one for each kind of window, and one for a data file | Source |
| `patterns/` | The three patterns of the look as files | Source. The pages use the CSS form in `tokens.json` |

## Brand

| File | Use |
| --- | --- |
| `brand/dokernel.svg` | The mark with the name, in the menu bar. The letters are outlines, so the file needs no font |
| `brand/dokernel_on_dark.svg` | The same with light letters, for a dark ground |
| `brand/mark.svg`, `brand/mark_on_dark.svg` | The mark alone |
| `brand/favicon.svg`, `brand/favicon.ico` | The browser tab icon |
| `brand/apple_touch_icon.png` | The icon for phones, 180 px |

The look study had a stand-in logo (four colour squares and a pixel name). The pages now use the DoKernel mark.

## Icons

- Grid of 24 by 24. Line of 2, round ends and round joins. No fill, but one part of an icon can be solid (`fill="currentColor"`), as the pushed column of `intervene`.
- The colour is `currentColor`: an icon takes the colour of the text around it.
- Keep the drawing 2 units away from the edge of the grid.

| Group | Icons |
| --- | --- |
| The three capabilities | `intervene`, `suppress`, `restore`, `influence` |
| Views and answers | `effect`, `compare`, `certificate`, `graph`, `outcome`, `abstain`, `check`, `bang` |
| Sheet tools | `sort`, `filter`, `reset`, `undo`, `redo`, `copy`, `search`, `settings`, `column`, `sheet` |
| Files and windows | `open`, `file`, `download`, `terminal` |
| General | `plus`, `close`, `chevron-down`, `chevron-right`, `play`, `more`, `help`, `info` |

`check` and `bang` are the two glyphs of the verdict tile (Identified, Abstained). They are drawn to be shown with a bold line (`ico-b`).

### In a page

The pages cannot load an icon file and give it the text colour, so `icons.js` holds all icons and puts them in the page as one hidden sprite.

```html
<script src="icons.js"></script>
<svg class="ico" aria-hidden="true"><use href="#ico-suppress"/></svg>
```

From a script: `Dok.icon('suppress')` gives the same markup, and `Dok.icons` is the list of names.

| Class | Size | Line on screen |
| --- | --- | --- |
| `ico ico-s` | 14 px | 1.7 px |
| `ico` | 18 px | 1.5 px |
| `ico ico-l` | 24 px | 2 px |
| `ico ico-b` | 24 px | 3 px |

### To add or change an icon

1. Add or change the file in `icons/`. Keep the first line (the `<svg>` element) as it is in the other files.
2. Make `icons.js` again:

```bash
node tools/make.mjs
```

## Window icons

- Grid of 32 by 32, full colour. Each one is a small window: ink outline of 1.5, a title bar in the colour of that window, a hard shadow of 2 below.
- They are legible at 20 px (the Window menu) and can be shown larger.
- Use them as `<img>`. The colours are fixed in the file and are the values of `tokens.json`. If a token changes, change the file too.

| File | Title bar token |
| --- | --- |
| `windows/sheet.svg` | `bar-sheet` |
| `windows/terminal.svg` | `bar-term` |
| `windows/effect.svg` | `bar-effect` |
| `windows/certificate.svg` | `bar-ok` |
| `windows/commands.svg` | `bar-help` |
| `windows/file-csv.svg` | none: a sheet of paper with a table |

## Patterns

| File | Token | Use |
| --- | --- | --- |
| `patterns/desk-dots.svg` | `dots` on `desk` | One tile of 18 by 18 for the desktop |
| `patterns/pinstripes.svg` | `stripes` | One tile of 8 by 4.75 for a large title bar, shown 11 high |
| `patterns/hatch.svg` | `hatch` | A square of 96 that shows the hatch of a suppressed column. Copy the `<pattern>` element to use it at a different size |
