# Design principles (web trainer)

How the interface in `web/` is built today, written down so that a change looks and
reads like the rest. Every rule here is taken from what `web/src` does; the reasons
are the ones the code or its comments give. Where the code shows a habit but not the
intent behind it, the question is in the last section.

This is about the interface. The solver's design is in
[neural-solver-design.md](neural-solver-design.md).

## The look

- **A card table.** A dark green felt background, cream cards with a serif face, and
  gold for the one thing to press. The colours and the two font stacks are named once,
  in the `@theme` block of `web/src/styles.css` (`felt-950` to `felt-100`, `card`,
  `ink`, `suit-red`, `gold`, `--font-sans`, `--font-card`). Use those names; do not
  write a new hex value into a component.
- **System fonts only.** Both stacks are fonts the device already has. No web font is
  downloaded (see [SECURITY.md](SECURITY.md): the page loads nothing from other
  hosts).
- **Cards are drawn in CSS**, sized from one variable, `--w` (`.pcard` and its
  `-xs`, `-sm`, `-lg` sizes). Cards of one rank overlap in a fan; different ranks sit
  apart. There are no card images.
- **Dark only.** `color-scheme: dark` is set so that native controls match the felt.
  There is no light theme.

## Building blocks

Use the components in `web/src/components/ui.tsx` before writing new markup:

| Component | Use |
| --- | --- |
| `Button` | `primary` (gold) for the one main action on a screen, `secondary` for the rest, `ghost` in the header |
| `Panel` | a group of related content: a rounded, slightly darker box |
| `Segmented` | a choice among a few short options (players: 2, 3, 4) |
| `Picker` | a choice among longer options, each with an optional hint line |
| `Sheet` | secondary content on demand (rules, card count): a bottom sheet on phones, a centred dialog on larger screens |

`Card`, `Table` and the grading components (`web/src/components/`) are shared by the
pages in the same way. The dialogs, selects, sliders and toggle groups are Radix UI,
which gives them keyboard and screen-reader behaviour; keep using it for those.

## Rules

1. **Phone first.** Every e2e test runs at desktop and at phone size
   (`web/playwright.config.ts`), and one checks that six cards side by side fit a
   375-pixel screen (`web/e2e/site.spec.ts`). Layouts are one column and widen at
   `sm:` and `lg:`; nav icons and long labels drop out at narrow widths rather than
   wrap. Safe-area insets are respected at the top and bottom of the shell and the
   sheet.
2. **Touch targets are large.** Buttons and pickers are at least `min-h-11`, nav tabs
   `min-h-10`, segmented options `min-h-9`.
3. **Everything that can be focused shows it**, with a gold outline
   (`focus-visible:outline-gold`). A selected card lifts and gets a gold ring, and
   says so with `aria-pressed`.
4. **A number never stands alone.** A win chance comes with its margin, the number
   of simulated games behind it, and what the scale means (`GRADE_SCALE` and
   `GradePanel` in `web/src/components/Grade.tsx`). Figures use `tabular-nums` so
   that columns line up. See [PRODUCT.md](PRODUCT.md), principles 1 and 4.
5. **Colour is never the only signal.** Grades are a coloured badge with the word in
   it. The special cards carry a gold dot and a tooltip saying what the card does.
   Suits are decoration only, and the rules sheet says so. Small cards drop the red.
6. **Text on colour keeps its contrast.** The Study grids use a one-hue scale of
   seven steps, dark to bright, and switch to dark text on the two brightest so that
   every cell stays at 4.5:1 or better (`web/src/lib/heat.ts`). Keep that property
   when adding a scale.
7. **Words for screen readers and tests.** A move is drawn as small cards and also
   has a sentence (`moveTitle`, `sr-only` text, `aria-label` on card buttons). Errors
   use `role="alert"`. Elements the tests drive have a `data-testid`; give new ones
   the same.
8. **Plain words, British spelling.** "Practise against the solver", "Costs about N
   points of win chance", "There is no page at this address". Say what happened and
   what it cost; no jargon without the plain version next to it. The How page is the
   model.
9. **Do not lose the player's work without asking.** Starting a new game during one
   asks "Abandon this game?" first. Settings and the session summary survive a
   reload, and the summary says it is "Kept on this device".
10. **Be honest about waiting.** The spinner class `.late` appears only once a
    calculation has taken 0.3 seconds, so quick answers do not flash. Calculations
    run in a Web Worker so that the page stays responsive.
11. **Motion is small and optional.** The only transition on cards is the lift on
    selection, and it is off under `prefers-reduced-motion`.
12. **Addresses work anywhere.** Routing uses the URL hash and every asset path is
    relative, so the site works from any folder of any static host
    (`web/vite.config.ts`). An old address that has moved redirects (`/faceup` to
    `/study`); an unknown one says so and offers a way back.

## State and structure

- Game state lives outside React, in the two controllers `web/src/lib/play.ts` and
  `watch.ts`, read through a small store. Components draw; they do not hold the game.
- Styling is Tailwind classes in the component. `web/src/styles.css` is for the
  theme, the cards and what classes cannot express.
- Formatting is Prettier (`web/.prettierrc`: single quotes, 100 columns) and lint is
  oxlint (`web/.oxlintrc.json`).

## Checking a change

Run the e2e tests and look at a screenshot at phone width: the commands are in the
[verify skill](../.claude/skills/verify/SKILL.md), "Web app".

## Open questions for the owner

- Is a light theme wanted, or is dark felt the design?
- Is there a target for accessibility (for example WCAG 2.2 AA throughout), or only
  the specific points above? Only the Study grids state a contrast figure.
- Grade colours run green to red (emerald, lime, amber, orange, rose) and are not in
  the theme block. Should they be named there, and were they chosen with colour-blind
  players in mind?
- The smallest text in use is `text-[0.6rem]` (the labels under the summary counts).
  Is there a floor for text size?
- Is there a list of browsers and screen sizes the site must support beyond the two
  the tests use (Desktop Chrome and Pixel 7)?
- A pre-launch UI review is mentioned in the commit history. Is there a written list
  of its rules that should replace or extend this file?
