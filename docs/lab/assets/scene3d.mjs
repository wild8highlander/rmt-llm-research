/**
 * scene3d.mjs — Three-dimensional figures of the laboratory.
 *
 * Four views are available:
 *
 *   1. `spectral`  — the measured surface lambda_max(layer, context length);
 *   2. `density`   — the measured spectral density rho(lambda, layer);
 *   3. `manifold`  — the measured activation manifold in the top three
 *                     principal directions;
 *   4. `ncrit`     — the analytic collapse-time surface T_crit(beta, mu_RLHF)
 *                     of the Caputo model of the repository.
 *
 * Views 1–3 are computed from the tensors produced by the running model;
 * view 4 is an analytic model and is labelled as such in the interface.
 * The rendering follows the visual identity of the repository — a near
 * black void, the cyan Marchenko-Pastur bulk, a golden outlier, violet
 * contours — through the cinematic layer in `cinema.mjs`.
 *
 * @module scene3d
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
    PALETTE,
    createStudio,
    createBackdrop,
    createComposer,
    withContours,
    precess,
    prefersReducedMotion,
} from './cinema.mjs';

/** Colour maps available for the measured surfaces. */
const COLORMAPS = {
    aurora: [
        [10, 32, 52], [14, 62, 84], [17, 96, 112], [24, 132, 130], [36, 166, 138],
        [70, 196, 138], [130, 216, 120], [186, 226, 92], [224, 214, 84], [242, 186, 72],
    ],
    ember: [
        [26, 12, 20], [58, 18, 30], [96, 26, 36], [134, 40, 38], [170, 60, 38],
        [200, 88, 38], [222, 122, 44], [236, 160, 62], [242, 198, 96], [246, 232, 150],
    ],
    ice: [
        [8, 20, 42], [12, 40, 78], [16, 66, 116], [22, 96, 150], [34, 128, 178],
        [58, 158, 198], [96, 186, 210], [144, 210, 218], [192, 230, 228], [234, 246, 244],
    ],
    spectral: [
        [48, 18, 59], [70, 107, 227], [40, 188, 235], [24, 232, 170], [122, 250, 96],
        [212, 245, 60], [250, 190, 40], [245, 116, 25], [214, 50, 22], [122, 4, 3],
    ],
};

/**
 * Interpolate a colour map.
 *
 * @param {string} name Colour map name.
 * @param {number} t Normalised position in [0, 1].
 * @returns {{r: number, g: number, b: number}} Colour.
 */
export function colormap(name, t) {
    const stops = COLORMAPS[name] ?? COLORMAPS.aurora;
    const clamped = Math.max(0, Math.min(1, t));
    const scaled = clamped * (stops.length - 1);
    const index = Math.min(stops.length - 2, Math.floor(scaled));
    const frac = scaled - index;
    const a = stops[index];
    const b = stops[index + 1];
    return {
        r: Math.round(a[0] + (b[0] - a[0]) * frac),
        g: Math.round(a[1] + (b[1] - a[1]) * frac),
        b: Math.round(a[2] + (b[2] - a[2]) * frac),
    };
}

/**
 * The interactive three-dimensional viewport of the laboratory.
 */
export class LabScene {
    /**
     * @param {HTMLElement} container Container element.
     */
    constructor(container) {
        this.container = container;
        this.mode = 'spectral';
        this.colormap = 'aurora';
        this.wireframe = false;
        this.measurement = null;
        this.analytics = null;
        this.reducedMotion = prefersReducedMotion();
        this.postEnabled = true;
        this.clock = new THREE.Timer();
        this.autoRotate = !this.reducedMotion;

        this.renderer = new THREE.WebGLRenderer({
            antialias: true,
            alpha: false,
            powerPreference: 'high-performance',
        });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setClearColor(PALETTE.void, 1);
        container.appendChild(this.renderer.domElement);

        // The loop stops rendering when the figure is off screen or when
        // the tab is in the background: a hidden canvas must not heat the
        // GPU of the visitor.
        this.visible = true;
        if (typeof IntersectionObserver === 'function') {
            const observer = new IntersectionObserver((entries) => {
                this.visible = entries.some((entry) => entry.isIntersecting);
            });
            observer.observe(this.renderer.domElement);
        }

        this.scene = new THREE.Scene();
        this.scene.fog = new THREE.FogExp2(PALETTE.void, 0.035);
        this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 200);
        this.camera.position.set(3.6, 2.15, 4.5);

        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.075;
        this.controls.target.set(0, -0.35, 0);
        this.controls.enablePan = false;
        this.controls.minDistance = 3;
        this.controls.maxDistance = 16;

        this.lights = createStudio(this.renderer, this.scene);

        this.backdrop = createBackdrop();
        this.scene.add(this.backdrop);

        this.grid = new THREE.GridHelper(10, 24, PALETTE.grid, 0x0f1622);
        this.grid.material.opacity = 0.55;
        this.grid.material.transparent = true;
        this.scene.add(this.grid);

        this.group = new THREE.Group();
        this.scene.add(this.group);

        this.axes = new THREE.AxesHelper(1.7);
        this.axes.material.transparent = true;
        this.axes.material.opacity = 0.75;
        this.scene.add(this.axes);

        const chain = createComposer(this.renderer, this.scene, this.camera);
        this.composer = chain.composer;
        this.film = chain.film;
        this.bloom = chain.bloom;
        this.setSize = chain.setSize;

        this.legend = this.createLegend();
        this.resize();
        this._onResize = () => this.resize();
        window.addEventListener('resize', this._onResize);
        this.animate();
    }

    /**
     * Build the colour legend element.
     *
     * @returns {HTMLElement} Legend element.
     */
    createLegend() {
        const element = document.createElement('div');
        element.className = 'lab3d-legend';
        element.innerHTML =
            '<span class="lab3d-legend-label">low</span>' +
            '<span class="lab3d-legend-bar"></span>' +
            '<span class="lab3d-legend-label">high</span>';
        this.container.appendChild(element);
        return element;
    }

    /**
     * Resize the renderer and the post chain.
     *
     * @returns {void}
     */
    resize() {
        const width = this.container.clientWidth || 640;
        const height = this.container.clientHeight || 420;
        this.renderer.setSize(width, height, false);
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.setSize(width, height);
    }

    /**
     * Select the figure to display.
     *
     * @param {string} mode One of spectral, density, manifold, ncrit.
     * @returns {void}
     */
    setMode(mode) {
        this.mode = mode;
        this.rebuild();
    }

    /**
     * Set the colour map.
     *
     * @param {string} name Colour map name.
     * @returns {void}
     */
    setColormap(name) {
        this.colormap = name;
        this.rebuild();
    }

    /**
     * Toggle wireframe rendering.
     *
     * @param {boolean} enabled Wireframe flag.
     * @returns {void}
     */
    setWireframe(enabled) {
        this.wireframe = enabled;
        this.rebuild();
    }

    /**
     * Set the measurement to visualise.
     *
     * @param {object} measurement Result of the engine measurement.
     * @param {object} analytics Analytic constants (Caputo model, zeta zeros).
     * @returns {void}
     */
    setData(measurement, analytics) {
        this.measurement = measurement;
        this.analytics = analytics;
        this.rebuild();
    }

    /**
     * Remove every mesh from the scene group.
     *
     * @returns {void}
     */
    clear() {
        while (this.group.children.length) {
            const child = this.group.children.pop();
            child.geometry?.dispose?.();
            if (child.material) {
                const materials = Array.isArray(child.material) ? child.material : [child.material];
                for (const material of materials) material.dispose?.();
            }
        }
    }

    /**
     * Rebuild the geometry for the current mode.
     *
     * @returns {void}
     */
    rebuild() {
        this.clear();
        if (!this.measurement) return;

        if (this.mode === 'spectral') this.buildSpectral();
        else if (this.mode === 'density') this.buildDensity();
        else if (this.mode === 'manifold') this.buildManifold();
        else if (this.mode === 'ncrit') this.buildNCrit();

        this.legend.style.display = this.mode === 'manifold' ? 'none' : 'flex';
    }

    /**
     * Build a matte surface material with contour isolines.
     *
     * @param {number} [levels] Number of contour bands.
     * @param {number} [colour] Contour colour.
     * @returns {THREE.MeshStandardMaterial} Material.
     */
    surfaceMaterial(levels = 14, colour = PALETTE.violet) {
        const material = new THREE.MeshStandardMaterial({
            vertexColors: true,
            roughness: 0.62,
            metalness: 0.06,
            side: THREE.DoubleSide,
            wireframe: this.wireframe,
        });
        return withContours(material, levels, colour);
    }

    /**
     * Build the measured lambda_max(layer, context length) surface.
     *
     * @returns {void}
     */
    buildSpectral() {
        const surface = this.measurement.surface ?? [];
        const rows = surface.length;
        const cols = surface.length ? surface[0].length : 0;
        if (!rows || !cols) return;

        const values = surface.flat().filter((v) => v !== null && isFinite(v));
        if (!values.length) return;
        const min = Math.min(...values);
        const max = Math.max(...values);
        const span = max - min || 1;

        const geometry = new THREE.PlaneGeometry(4.4, 3.2, cols - 1, rows - 1);
        const position = geometry.attributes.position;
        const colors = new Float32Array(position.count * 3);
        const valueAttribute = new Float32Array(position.count);

        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const index = r * cols + c;
                const value = surface[r][c];
                const usable = value !== null && value !== undefined && isFinite(value);
                const norm = usable ? (value - min) / span : 0;
                const colour = colormap(this.colormap, norm);
                colors[index * 3] = colour.r / 255;
                colors[index * 3 + 1] = colour.g / 255;
                colors[index * 3 + 2] = colour.b / 255;
                valueAttribute[index] = norm;
                const y = usable ? norm * 1.7 : 0;
                position.setZ(index, Number.isFinite(y) ? y : 0);
            }
        }
        geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        geometry.setAttribute('aValue', new THREE.BufferAttribute(valueAttribute, 1));
        geometry.computeVertexNormals();

        const mesh = new THREE.Mesh(geometry, this.surfaceMaterial(16, PALETTE.violet));
        mesh.rotation.x = -Math.PI / 2;
        mesh.position.y = -1.25;
        mesh.receiveShadow = true;
        mesh.castShadow = true;
        this.group.add(mesh);

        // The measured ridge, drawn in the brand cyan.
        const ridgePoints = [];
        for (let r = 0; r < rows; r++) {
            const row = surface[r];
            let best = -1;
            let bestValue = -Infinity;
            row.forEach((value, c) => {
                if (value !== null && isFinite(value) && value > bestValue) {
                    bestValue = value;
                    best = c;
                }
            });
            if (best < 0) continue;
            const x = -2.2 + (best / Math.max(cols - 1, 1)) * 4.4;
            const z = -1.6 + (r / Math.max(rows - 1, 1)) * 3.2;
            const y = ((bestValue - min) / span) * 1.7 - 1.25;
            ridgePoints.push(new THREE.Vector3(x, y, z));
        }
        if (ridgePoints.length > 1) {
            const ridgeGeometry = new THREE.BufferGeometry().setFromPoints(ridgePoints);
            const ridgeMaterial = new THREE.LineBasicMaterial({
                color: PALETTE.cyan,
                transparent: true,
                opacity: 0.9,
            });
            this.group.add(new THREE.Line(ridgeGeometry, ridgeMaterial));
        }

        // Golden markers on the layers whose outlier has left the bulk.
        const markerGeometry = new THREE.SphereGeometry(0.055, 16, 12);
        const markerMaterial = new THREE.MeshStandardMaterial({
            color: PALETTE.gold,
            emissive: new THREE.Color(PALETTE.gold).multiplyScalar(0.55),
            roughness: 0.35,
            metalness: 0.5,
        });
        const layers = this.measurement.layers ?? [];
        for (const spec of layers) {
            if (!spec.signalDetected) continue;
            const r = spec.layer;
            if (r >= rows) continue;
            const row = surface[r];
            let best = 0;
            let bestValue = -Infinity;
            row.forEach((value, c) => {
                if (value !== null && isFinite(value) && value > bestValue) {
                    bestValue = value;
                    best = c;
                }
            });
            const x = -2.2 + (best / Math.max(cols - 1, 1)) * 4.4;
            const z = -1.6 + (r / Math.max(rows - 1, 1)) * 3.2;
            const y = ((bestValue - min) / span) * 1.7 - 1.05;
            const marker = new THREE.Mesh(markerGeometry, markerMaterial);
            marker.position.set(x, y, z);
            this.group.add(marker);
        }

        this.grid.position.y = -1.25;
        this.axes.position.y = -1.25;
        this.axes.scale.setScalar(1.5);
    }

    /**
     * Build the measured spectral density rho(lambda, layer).
     *
     * @returns {void}
     */
    buildDensity() {
        const layers = this.measurement.layers ?? [];
        if (!layers.length) return;

        const bins = 56;
        const densities = [];
        let maxDensity = 0;
        let maxLambda = 0;

        for (const spec of layers) {
            const eigenvalues = (spec.eigenvalues ?? []).filter((v) => v > 0);
            const upper = Math.max(...layers.map((s) => s.mpUpper || 0), ...eigenvalues, 1e-9);
            const counts = new Array(bins).fill(0);
            for (const value of eigenvalues) {
                const index = Math.min(bins - 1, Math.floor((value / upper) * bins));
                counts[index] += 1;
            }
            const total = eigenvalues.length || 1;
            const row = counts.map((count) => count / total);
            densities.push(row);
            maxDensity = Math.max(maxDensity, ...row);
            maxLambda = Math.max(maxLambda, upper);
        }

        const rows = densities.length;
        const cols = bins;
        const geometry = new THREE.PlaneGeometry(4.4, 3.2, cols - 1, rows - 1);
        const position = geometry.attributes.position;
        const colors = new Float32Array(position.count * 3);
        const valueAttribute = new Float32Array(position.count);

        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const index = r * cols + c;
                const norm = maxDensity ? densities[r][c] / maxDensity : 0;
                const colour = colormap(this.colormap, norm);
                colors[index * 3] = colour.r / 255;
                colors[index * 3 + 1] = colour.g / 255;
                colors[index * 3 + 2] = colour.b / 255;
                valueAttribute[index] = norm;
                position.setZ(index, norm * 1.7);
            }
        }
        geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        geometry.setAttribute('aValue', new THREE.BufferAttribute(valueAttribute, 1));
        geometry.computeVertexNormals();

        const mesh = new THREE.Mesh(geometry, this.surfaceMaterial(18, PALETTE.cyan));
        mesh.rotation.x = -Math.PI / 2;
        mesh.position.y = -1.25;
        mesh.receiveShadow = true;
        this.group.add(mesh);

        // The Marchenko-Pastur reference profile of the deepest layer.
        const reference = layers[layers.length - 1];
        const points = [];
        for (let i = 0; i <= 120; i++) {
            const fraction = i / 120;
            const lambda = reference.mpLower + fraction * (reference.mpUpper - reference.mpLower);
            const density = mpDensityValue(lambda, reference.q, reference.sigma2);
            const x = -2.2 + fraction * 4.4;
            const z = 1.6;
            const y = (density / (maxDensity || 1)) * 1.7 - 1.25;
            points.push(new THREE.Vector3(x, y, z));
        }
        const referenceGeometry = new THREE.BufferGeometry().setFromPoints(points);
        const referenceMaterial = new THREE.LineBasicMaterial({
            color: PALETTE.cyan,
            transparent: true,
            opacity: 0.95,
        });
        this.group.add(new THREE.Line(referenceGeometry, referenceMaterial));

        this.grid.position.y = -1.25;
        this.axes.position.y = -1.25;
    }

    /**
     * Build the 3D scatter of the measured activation manifold.
     *
     * @returns {void}
     */
    buildManifold() {
        const manifold = this.measurement.manifold;
        const rows = this.measurement.manifoldRows;
        if (!manifold || !manifold.vectors || manifold.vectors.length < 3) return;
        if (!rows || !rows.length) return;

        const geometry = new THREE.BufferGeometry();
        const points = [];
        const colors = new Float32Array(rows.length * 3);
        const scales = [0, 1, 2].map((axis) => {
            const values = rows.map((row) => row[axis]);
            const min = Math.min(...values);
            const max = Math.max(...values);
            return { min, max: max - min || 1 };
        });

        rows.forEach((row, index) => {
            const x = (row[0] - scales[0].min) / scales[0].max - 0.5;
            const y = (row[1] - scales[1].min) / scales[1].max - 0.5;
            const z = (row[2] - scales[2].min) / scales[2].max - 0.5;
            points.push(x * 3.4, y * 3.4, z * 3.4);
            const colour = colormap(this.colormap, index / Math.max(rows.length - 1, 1));
            colors[index * 3] = colour.r / 255;
            colors[index * 3 + 1] = colour.g / 255;
            colors[index * 3 + 2] = colour.b / 255;
        });

        geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
        geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        const material = new THREE.PointsMaterial({
            size: 0.06,
            vertexColors: true,
            sizeAttenuation: true,
        });
        this.group.add(new THREE.Points(geometry, material));

        this.grid.position.y = -1.8;
        this.axes.position.y = -1.8;
    }

    /**
     * Build the analytic Caputo collapse-time surface.
     *
     * @returns {void}
     */
    buildNCrit() {
        const size = 48;
        const geometry = new THREE.PlaneGeometry(4.4, 3.2, size - 1, size - 1);
        const position = geometry.attributes.position;
        const colors = new Float32Array(position.count * 3);
        const valueAttribute = new Float32Array(position.count);

        let maxValue = 0;
        const grid = [];
        for (let r = 0; r < size; r++) {
            const row = [];
            for (let c = 0; c < size; c++) {
                const mu = 0.05 + (c / (size - 1)) * 3.0;
                const b = 0.05 + (r / (size - 1)) * 0.9;
                const value = Math.pow(mu, -1 / b);
                row.push(value);
                maxValue = Math.max(maxValue, value);
            }
            grid.push(row);
        }

        for (let r = 0; r < size; r++) {
            for (let c = 0; c < size; c++) {
                const index = r * size + c;
                const norm = maxValue ? grid[r][c] / maxValue : 0;
                const colour = colormap(this.colormap, norm);
                colors[index * 3] = colour.r / 255;
                colors[index * 3 + 1] = colour.g / 255;
                colors[index * 3 + 2] = colour.b / 255;
                valueAttribute[index] = norm;
                position.setZ(index, norm * 1.7);
            }
        }
        geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        geometry.setAttribute('aValue', new THREE.BufferAttribute(valueAttribute, 1));
        geometry.computeVertexNormals();

        const material = new THREE.MeshStandardMaterial({
            vertexColors: true,
            roughness: 0.72,
            metalness: 0.04,
            side: THREE.DoubleSide,
            wireframe: this.wireframe,
        });
        const mesh = new THREE.Mesh(geometry, withContours(material, 20, PALETTE.gold));
        mesh.rotation.x = -Math.PI / 2;
        mesh.position.y = -1.25;
        mesh.receiveShadow = true;
        this.group.add(mesh);

        this.grid.position.y = -1.25;
        this.axes.position.y = -1.25;
    }

    /**
     * Render loop with the cinematic post chain.
     *
     * @returns {void}
     */
    animate() {
        this._frame = requestAnimationFrame(() => this.animate());
        if (!this.visible || (typeof document !== 'undefined' && document.hidden)) return;
        this.clock.update();
        const delta = Math.min(this.clock.getDelta(), 0.05);
        const elapsed = this.clock.getElapsed();

        this.controls.update();
        if (this.autoRotate && !this.controls.enabled === false) {
            precess(this.camera, elapsed, 0.16, !this.reducedMotion);
        }

        this.backdrop.material.uniforms.uTime.value = elapsed;
        this.film.uniforms.uTime.value = elapsed;
        this.bloom.strength = 0.38 + Math.sin(elapsed * 0.25) * 0.04;

        if (this.postEnabled === false) {
            this.renderer.render(this.scene, this.camera);
        } else {
            this.composer.render(delta);
        }
    }

    /**
     * Toggle the cinematic post-processing chain.
     *
     * @param {boolean} enabled Whether the film grade is applied.
     * @returns {void}
     */
    setPostEnabled(enabled) {
        this.postEnabled = enabled;
    }

    /**
     * Release GPU resources.
     *
     * @returns {void}
     */
    dispose() {
        cancelAnimationFrame(this._frame);
        window.removeEventListener('resize', this._onResize);
        this.clear();
        this.controls.dispose();
        this.composer.dispose?.();
        this.renderer.dispose();
        this.renderer.domElement.remove();
    }
}

/**
 * Marchenko-Pastur density (local copy used for the reference profile).
 *
 * @param {number} lam Eigenvalue.
 * @param {number} q Aspect ratio.
 * @param {number} sigma2 Variance.
 * @returns {number} Density.
 */
function mpDensityValue(lam, q, sigma2) {
    const sq = Math.sqrt(q);
    const lower = sigma2 * (1 - sq) ** 2;
    const upper = sigma2 * (1 + sq) ** 2;
    if (!(lam > lower && lam < upper) || lam <= 0) return 0;
    return Math.sqrt((upper - lam) * (lam - lower)) / (2 * Math.PI * sigma2 * lam * q);
}
