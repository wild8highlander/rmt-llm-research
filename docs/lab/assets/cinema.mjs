/**
 * cinema.mjs — Cinematic rendering layer of the laboratory.
 *
 * The visual identity of the repository is a near-black void, a faint
 * grid, the cyan Marchenko-Pastur density and a single golden outlier
 * (see `assets/visuals/hero-2x.png`).  This module turns that identity
 * into a rendering system:
 *
 *   - a three-point studio rig (warm key, cool teal fill, violet rim);
 *   - ACES filmic tone mapping with sRGB output;
 *   - soft shadows with a bias tuned against acne;
 *   - a backdrop shader that reproduces the brand grid and adds a slow
 *     aurora haze;
 *   - a post chain: bloom on the emissive accents, then a "film" pass
 *     with vignette, chromatic aberration, grain and a gentle grade.
 *
 * Everything is real-time, GPU-side and dependency-free beyond three.js.
 *
 * @module cinema
 */

import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

/** Brand palette, sampled from the repository's own visual identity. */
export const PALETTE = {
    void: 0x06090d,
    grid: 0x16202e,
    cyan: 0x2ad4e6,
    cyanDeep: 0x0e6f86,
    gold: 0xe8b04b,
    violet: 0x9b7bf0,
    stone: 0xb9b3a6,
    text: 0xc9d1d9,
};

/**
 * The film pass: vignette, chromatic aberration, grain and a subtle
 * teal-shadow / amber-highlight grade.
 *
 * @type {object} Shader definition consumed by {@link createComposer}.
 */
export const FilmShader = {
    name: 'RmtFilmShader',
    uniforms: {
        tDiffuse: { value: null },
        uTime: { value: 0 },
        uResolution: { value: new THREE.Vector2(1, 1) },
        uVignette: { value: 1.05 },
        uGrain: { value: 0.016 },
        uAberration: { value: 0.0016 },
        uGrade: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform float uTime;
        uniform vec2 uResolution;
        uniform float uVignette;
        uniform float uGrain;
        uniform float uAberration;
        uniform float uGrade;
        varying vec2 vUv;

        float hash(vec2 p) {
            p = fract(p * vec2(443.897, 441.423));
            p += dot(p, p + 19.19);
            return fract(p.x * p.y);
        }

        void main() {
            vec2 uv = vUv;
            vec2 centred = uv - 0.5;
            float r2 = dot(centred, centred);

            // Radial chromatic aberration: strongest at the frame edge.
            vec2 offset = centred * uAberration * (0.35 + r2 * 2.4);
            vec3 colour;
            colour.r = texture2D(tDiffuse, uv + offset).r;
            colour.g = texture2D(tDiffuse, uv).g;
            colour.b = texture2D(tDiffuse, uv - offset).b;

            // Grade: cool shadows, warm highlights, gentle S-curve.
            vec3 shadowTint = vec3(0.94, 1.00, 1.06);
            vec3 highTint = vec3(1.05, 1.00, 0.94);
            float luma = dot(colour, vec3(0.2126, 0.7152, 0.0722));
            vec3 tint = mix(shadowTint, highTint, smoothstep(0.12, 0.85, luma));
            colour = mix(colour, colour * tint, uGrade);
            colour = colour * colour * (3.0 - 2.0 * colour) * 0.12 + colour * 0.88;

            // Vignette.
            float vig = smoothstep(0.92, 0.18, r2 * uVignette * 1.6);
            colour *= mix(0.55, 1.0, vig);

            // Film grain, slightly stronger in the shadows.
            float g = hash(uv * uResolution + fract(uTime) * 137.0) - 0.5;
            colour += g * uGrain * (0.8 - luma * 0.45);

            gl_FragColor = vec4(colour, 1.0);
        }
    `,
};

/**
 * Build the studio rig: tone mapping, shadows and the three-point light
 * setup used by every figure of the laboratory.
 *
 * @param {THREE.WebGLRenderer} renderer Renderer to configure.
 * @param {THREE.Scene} scene Scene to light.
 * @returns {{key: THREE.DirectionalLight, fill: THREE.DirectionalLight, rim: THREE.DirectionalLight, hemi: THREE.HemisphereLight}} Lights.
 */
export function createStudio(renderer, scene) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;

    // An image-based light: the room the scene is staged in, convolved
    // into an environment map. Metals and glass get their reflections from
    // here, which is what separates a render from a set of coloured
    // primitives.
    if (renderer && typeof THREE.PMREMGenerator === 'function') {
        const pmrem = new THREE.PMREMGenerator(renderer);
        const room = new RoomEnvironment();
        const environment = pmrem.fromScene(room, 0.04);
        scene.environment = environment.texture;
        scene.environmentIntensity = 0.35;
        room.dispose?.();
        pmrem.dispose();
    }

    const hemi = new THREE.HemisphereLight(0x1d3a52, 0x070a0f, 0.55);
    scene.add(hemi);

    // Warm key light with soft shadows.
    const key = new THREE.DirectionalLight(0xffd9a8, 2.4);
    key.position.set(4.5, 6.5, 3.2);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 1;
    key.shadow.camera.far = 24;
    key.shadow.camera.left = -5;
    key.shadow.camera.right = 5;
    key.shadow.camera.top = 5;
    key.shadow.camera.bottom = -5;
    key.shadow.bias = -0.0006;
    key.shadow.normalBias = 0.022;
    scene.add(key);

    // Cool teal fill from the opposite side.
    const fill = new THREE.DirectionalLight(0x5fd8ec, 0.75);
    fill.position.set(-4.5, 2.0, -2.4);
    scene.add(fill);

    // Violet rim to separate the subject from the void.
    const rim = new THREE.DirectionalLight(0xa78bfa, 1.05);
    rim.position.set(-1.5, 1.2, -6.0);
    scene.add(rim);

    return { key, fill, rim, hemi };
}

/**
 * The backdrop: the brand grid on near-black, with a slow aurora haze.
 *
 * @returns {THREE.Mesh} Backdrop mesh (add it to the scene).
 */
export function createBackdrop() {
    const geometry = new THREE.PlaneGeometry(140, 140, 1, 1);
    const material = new THREE.ShaderMaterial({
        depthWrite: false,
        depthTest: false,
        uniforms: {
            uTime: { value: 0 },
            uGrid: { value: new THREE.Color(PALETTE.grid) },
            uCyan: { value: new THREE.Color(PALETTE.cyan) },
            uViolet: { value: new THREE.Color(PALETTE.violet) },
        },
        vertexShader: /* glsl */ `
            varying vec2 vUv;
            void main() {
                vUv = uv;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
        `,
        fragmentShader: /* glsl */ `
            uniform float uTime;
            uniform vec3 uGrid;
            uniform vec3 uCyan;
            uniform vec3 uViolet;
            varying vec2 vUv;

            float hash(vec2 p) {
                return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
            }

            float noise(vec2 p) {
                vec2 i = floor(p);
                vec2 f = fract(p);
                vec2 u = f * f * (3.0 - 2.0 * f);
                return mix(
                    mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
                    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
                    u.y
                );
            }

            float fbm(vec2 p) {
                float value = 0.0;
                float amplitude = 0.5;
                for (int i = 0; i < 4; i++) {
                    value += amplitude * noise(p);
                    p *= 2.02;
                    amplitude *= 0.5;
                }
                return value;
            }

            void main() {
                vec2 uv = vUv;

                // Faint brand grid.
                vec2 gridUv = uv * vec2(120.0, 120.0);
                vec2 gridCell = abs(fract(gridUv) - 0.5);
                float line = smoothstep(0.48, 0.5, max(gridCell.x, gridCell.y));
                float gridMask = 1.0 - smoothstep(0.0, 0.35, length(uv - 0.5));

                // Slow aurora haze.
                float t = uTime * 0.045;
                float haze = fbm(uv * vec2(2.6, 1.4) + vec2(t, -t * 0.6));
                float haze2 = fbm(uv * vec2(4.1, 2.2) - vec2(t * 0.7, t * 0.35));
                float band = smoothstep(0.48, 0.92, haze) * smoothstep(0.15, 0.85, 1.0 - uv.y);

                vec3 colour = vec3(0.024, 0.035, 0.051);
                colour += uGrid * line * 0.5 * gridMask;
                colour += uCyan * band * 0.05;
                colour += uViolet * smoothstep(0.55, 1.0, haze2) * 0.035;

                // Gentle radial falloff into the void.
                float falloff = smoothstep(1.05, 0.18, length((uv - 0.5) * vec2(1.4, 1.0)));
                colour *= mix(0.55, 1.0, falloff);

                gl_FragColor = vec4(colour, 1.0);
            }
        `,
    });

    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.z = -12;
    mesh.renderOrder = -100;
    mesh.frustumCulled = false;
    mesh.userData.isBackdrop = true;
    return mesh;
}

/**
 * Build the post-processing chain: render, bloom, film, output.
 *
 * @param {THREE.WebGLRenderer} renderer Renderer.
 * @param {THREE.Scene} scene Scene.
 * @param {THREE.Camera} camera Camera.
 * @returns {{composer: EffectComposer, film: ShaderPass, bloom: UnrealBloomPass, setSize: function(number, number): void}} Chain.
 */
export function createComposer(renderer, scene, camera) {
    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));

    const bloom = new UnrealBloomPass(
        new THREE.Vector2(window.innerWidth, window.innerHeight),
        0.42,
        0.65,
        0.82,
    );
    composer.addPass(bloom);

    const film = new ShaderPass(FilmShader);
    composer.addPass(film);

    composer.addPass(new OutputPass());

    const setSize = (width, height) => {
        composer.setSize(width, height);
        bloom.setSize(width, height);
        film.uniforms.uResolution.value.set(width, height);
    };

    return { composer, film, bloom, setSize };
}

/**
 * Slow cinematic camera precession with a clamped delta time.
 *
 * @param {THREE.PerspectiveCamera} camera Camera to move.
 * @param {number} elapsed Seconds since start.
 * @param {number} [intensity] Orbit amplitude in radians.
 * @param {boolean} [enabled] Whether the motion runs.
 * @returns {void}
 */
export function precess(camera, elapsed, intensity = 0.16, enabled = true) {
    if (!enabled) return;
    const angle = elapsed * 0.08;
    const radius = camera.position.length();
    const targetAngle = angle;
    camera.position.x = Math.cos(targetAngle) * radius * (1 - intensity * 0.12);
    camera.position.z = Math.sin(targetAngle) * radius * (1 - intensity * 0.12);
    camera.position.y += Math.sin(elapsed * 0.35) * 0.0016;
    camera.lookAt(0, 0, 0);
}

/**
 * Whether the visitor asked for reduced motion.
 *
 * @returns {boolean} True when the preference is set.
 */
export function prefersReducedMotion() {
    return (
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
}

/**
 * Add contour isolines to a surface material.
 *
 * The value that drives the colour of the surface is passed as a vertex
 * attribute, so the shader can draw thin bright isolines wherever the
 * normalised value crosses a multiple of 1/n.  This is the same visual
 * device as the violet contours of the repository's brand artwork.
 *
 * @param {THREE.Material} material Material to patch.
 * @param {number} [levels] Number of contour bands.
 * @param {THREE.Color} [colour] Contour colour.
 * @returns {THREE.Material} The same material.
 */
export function withContours(material, levels = 14, colour = PALETTE.violet) {
    material.onBeforeCompile = (shader) => {
        shader.uniforms.uContourColour = { value: new THREE.Color(colour) };
        shader.uniforms.uLevels = { value: levels };
        shader.vertexShader =
            'attribute float aValue;\nvarying float vValue;\n' +
            shader.vertexShader.replace(
                '#include <begin_vertex>',
                '#include <begin_vertex>\n    vValue = aValue;',
            );
        shader.fragmentShader =
            'uniform vec3 uContourColour;\nuniform float uLevels;\nvarying float vValue;\n' +
            shader.fragmentShader.replace(
                '#include <dithering_fragment>',
                '#include <dithering_fragment>\n' +
                '    float band = abs(fract(vValue * uLevels) - 0.5);\n' +
                '    float line = smoothstep(0.06, 0.0, band) * 0.55;\n' +
                '    gl_FragColor.rgb = mix(gl_FragColor.rgb, uContourColour, line);',
            );
    };
    material.customProgramCacheKey = () => `contours-${levels}-${colour}`;
    return material;
}
