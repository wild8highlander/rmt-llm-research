/**
 * landing.mjs — the hero canvases of the landing pages.
 *
 * The heroes are imported on demand, so a page without a hero pays nothing.
 *
 * The mount is driven by `document$` and not by an inline
 * `<script type="module">` inside the markdown. Material replaces the
 * content of the page on an instant navigation and re-inserts the scripts it
 * finds there as classic scripts — an inline module then dies with
 * "Cannot use import statement outside a module" and the canvas stays blank.
 * A module loaded from the head survives every navigation.
 *
 * @module landing
 */

/**
 * @typedef {object} Hero
 * @property {string} id Id of the canvas element on the page.
 * @property {string} module Module to import, relative to this file.
 * @property {(module: any, element: Element) => unknown} mount Mount function.
 */

/** @type {Hero[]} */
const HEROES = [
    {
        id: 'lab-landing-hero',
        module: '../lab/assets/hero.mjs',
        mount: (module, element) => module.mountHero(element),
    },
    {
        id: 'nl-hero',
        module: '../neural-lab/assets/neural-lab.mjs',
        mount: (module) => module.mountNeuralLab(),
    },
];

/** Handles of the animations that are currently running. */
let running = [];

/**
 * Stop the animations of the previous page and mount the ones of this page.
 *
 * @returns {void}
 */
function mountHeroes() {
    for (const handle of running) {
        if (handle && typeof handle.destroy === 'function') {
            try {
                handle.destroy();
            } catch (error) {
                console.error('landing: could not stop the previous hero', error);
            }
        }
    }
    running = [];

    for (const hero of HEROES) {
        const element = document.getElementById(hero.id);
        if (!element) {
            continue;
        }
        import(hero.module)
            .then((module) => {
                const handle = hero.mount(module, element);
                if (handle && typeof handle.destroy === 'function') {
                    running.push(handle);
                }
            })
            .catch((error) => {
                console.error('landing: mounting failed', hero.id, error);
            });
    }
}

if (typeof document$ === 'function') {
    document$.subscribe(mountHeroes);
} else {
    window.addEventListener('load', mountHeroes);
}
